"""Run a frozen external benchmark ONLY after independent ISL annotation.
No direct lookup; no test rows inserted into mapping, index or model.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, random, statistics, sys, time
from pathlib import Path
from metrics_eval import BACKEND_DIR
sys.path.insert(0,str(BACKEND_DIR))
from research_retrieval import normalized,select_context
from run_context_selection_pilot import edit_distance

def load_reviewed(path, min_rows=200):
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    if len(rows)<min_rows: raise ValueError(f"Need {min_rows} reviewed examples; found {len(rows)}")
    seen=set()
    for row in rows:
        q=normalized(row.get("english_input",""))
        reference=(row.get("reference_gloss_1") or "").strip()
        if not q or not reference or row.get("review_status","").strip().lower()!="approved":
            raise ValueError(f"{row.get('id','?')}: independent review/label missing")
        if q in seen: raise ValueError("Duplicate test input")
        seen.add(q)
    return rows

def evaluate(records):
    import sacrebleu
    refs=[r["refs"][0] for r in records]
    alternate=[r["refs"][1] if len(r["refs"])>1 else r["refs"][0] for r in records]
    hyps=[r["hypothesis"] for r in records]
    exact=sum(r["hypothesis"] in r["refs"] for r in records)
    edits=[min((edit_distance(r["hypothesis"].split(),ref.split()),len(ref.split())) for ref in r["refs"]) for r in records]
    return {"n":len(records),"bleu":sacrebleu.corpus_bleu(hyps,[refs,alternate],tokenize="none").score,
            "exact_match":exact/len(records),"gloss_error_rate":sum(x[0] for x in edits)/sum(x[1] for x in edits),
            "mean_ms":statistics.fmean(r["ms"] for r in records)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reviewed",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True,help="Frozen candidate checkpoint directory")
    p.add_argument("--min-rows",type=int,default=200,help="200 for project benchmark; separately disclose smaller external pilots")
    args=p.parse_args()
    rows=load_reviewed(args.reviewed,args.min_rows)
    if args.out.exists():raise ValueError("Refusing to overwrite experiment")
    manifest=json.loads((BACKEND_DIR/"data/splits.json").read_text(encoding="utf-8"))["sentences"]
    known={normalized(s) for s in manifest}
    with (BACKEND_DIR/"augmented_glosses.csv").open(encoding="utf-8",errors="replace",newline="") as f:
        known.update(normalized(r["input"]) for r in csv.DictReader(f))
    assert not known & {normalized(r["english_input"]) for r in rows}, "Exact duplicate with source or augmented data"
    import rag,gloss_generator
    from main import stage_generate,_normalise_gloss
    from fallback_gloss import fallback_gloss
    train={normalized(s) for s,e in manifest.items() if e["split"]=="train"}
    assert set(map(normalized,rag.load_index_sentences()))==train
    if not (args.candidate/"TRAINING_INFO.txt").exists():raise ValueError("Candidate not available")
    # Score the SAME frozen candidate with retrieval on/off. Original live
    # checkpoint is not overwritten. Rule-only baseline has no retrieval.
    gloss_generator.MODEL_DIR=args.candidate.resolve();gloss_generator.reset_model_state()
    assert gloss_generator.supports_context_prompt() and gloss_generator.load_model()
    records={name:[] for name in ("rule","off","dense","selective")}
    rng=random.Random(42)
    for row in rows:
        q=row["english_input"]
        # Preserve reference token order; uppercase and whitespace only.
        refs=[" ".join(x.upper().split()) for x in [row["reference_gloss_1"],row.get("valid_alternative_gloss") or ""] if x.strip()]
        t=time.perf_counter()
        pool=rag.search(q,top_k=len(train))
        retrieve_ms=(time.perf_counter()-t)*1000
        assert len(pool)==len(train) and all(normalized(e["sentence"]) in train for e in pool)
        cases=[("rule",[]),("off",[]),("dense",pool[:2]),("selective",select_context(q,pool))]
        rng.shuffle(cases)
        for name,examples in cases:
            t=time.perf_counter()
            result={"glosses":_normalise_gloss(fallback_gloss(q),q,keep_fingerspelled_amplifiers=True),"method":"rule"} if name=="rule" else stage_generate(q,examples,bool(examples),allow_exact_match=False)
            assert result["method"] not in ("direct_lookup","rag")
            records[name].append({"id":row["id"],"english":q,"phenomenon":row.get("phenomenon"),"refs":refs,
                "hypothesis":" ".join(result["glosses"].upper().split()),"method":result["method"],
                "examples":[e["sentence"] for e in examples],"ms":(time.perf_counter()-t)*1000+(retrieve_ms if name in ("dense","selective") else 0)})
    artifact={"dataset_sha256":hashlib.sha256(args.reviewed.read_bytes()).hexdigest(),
      "candidate_sha256":hashlib.sha256((args.candidate/"model.safetensors").read_bytes()).hexdigest(),
      "summary":{name:evaluate(rs) for name,rs in records.items()},"records":records}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(artifact,indent=2),encoding="utf-8")
    print(json.dumps(artifact["summary"],indent=2))
if __name__=="__main__":main()
