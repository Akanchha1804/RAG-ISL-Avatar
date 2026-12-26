"""Development-only controlled research pilot. Preserves production/checkpoints.
The experimental retrieval-bank fraction is NOT a model training-data fraction.
"""
from __future__ import annotations
import argparse, hashlib, json, random, statistics, sys, time
from pathlib import Path
from metrics_eval import BACKEND_DIR, bleu_score, rouge_l_mean, load_refs
sys.path.insert(0, str(BACKEND_DIR))
from research_retrieval import normalized, select_context

def edit_distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):
            cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

def aggregate(rows):
    hypotheses=[r["hypothesis"] for r in rows]
    refs=[r["reference"] for r in rows]
    exact=sum(normalized(a)==normalized(b) for a,b in zip(hypotheses,refs))
    return {"n":len(rows),"bleu":bleu_score(hypotheses,refs),"rouge_l":rouge_l_mean(hypotheses,refs),
            "exact":exact,"exact_rate":exact/len(rows),
            "gloss_error_rate":sum(edit_distance(a.split(),b.split()) for a,b in zip(hypotheses,refs))/sum(len(b.split()) for b in refs),
            "mean_ms":statistics.fmean(r["ms"] for r in rows),
            "fallbacks":sum(r["method"]=="word_by_word" for r in rows)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists(): raise SystemExit("Refusing to overwrite an existing experiment")
    import rag
    from main import stage_generate, _normalise_gloss
    from fallback_gloss import fallback_gloss
    from gloss_generator import supports_context_prompt,is_model_available
    manifest_path=BACKEND_DIR/"data"/"splits.json"
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))["sentences"]
    train={normalized(s) for s,e in manifest.items() if e["split"]=="train"}
    val={normalized(s) for s,e in manifest.items() if e["split"]=="val"}
    test={normalized(s) for s,e in manifest.items() if e["split"]=="test"}
    assert not train & (val|test) and not val & test
    bank={normalized(s) for s in rag.load_index_sentences()}
    assert bank==train, (len(bank),len(train))
    holds={normalized(s) for s in (BACKEND_DIR/"eval"/"review_hold.txt").read_text(encoding="utf-8").splitlines()}
    refs=[r for r in load_refs() if normalized(r["sentence"]) in val-holds]
    assert refs and supports_context_prompt() and is_model_available(), "Context checkpoint not ready"
    warm=rag.search("warm up",top_k=len(train)); assert len(warm)==len(train)
    stage_generate("warm up",[],False,allow_exact_match=False)
    shuffled=sorted(train);random.Random(42).shuffle(shuffled)
    subsets={str(n):set(shuffled[:n]) for n in (18,36,len(train))}
    records={}
    def record(name, r, examples, generated, ms):
        hypothesis=generated["glosses"]
        method=generated["method"]
        assert method not in {"direct_lookup","rag"}
        records.setdefault(name,[]).append({"sentence":r["sentence"],"reference":r["reference"],"hypothesis":hypothesis,
          "method":method,"ms":round(ms,2),"examples":[{"sentence":e["sentence"],"similarity":e["similarity"],"context_score":e.get("context_score")} for e in examples]})
    for i,r in enumerate(refs):
        query=r["sentence"]
        start=time.perf_counter()
        full=rag.search(query,top_k=len(train))
        retrieve_ms=(time.perf_counter()-start)*1000
        assert len(full)==len(train) and all(normalized(e["sentence"]) in train for e in full)
        t=time.perf_counter()
        rule=_normalise_gloss(fallback_gloss(query),query,keep_fingerspelled_amplifiers=True)
        record("rule",r,[],{"glosses":rule,"method":"rule"},(time.perf_counter()-t)*1000)
        variants={"off":[]}
        for n,subset in subsets.items():
            available=[e for e in full if normalized(e["sentence"]) in subset]
            variants["dense_"+n]=available[:2]
            variants["selective_"+n]=select_context(query,available)
        ordered=list(variants.items())
        if i%2: ordered.reverse()
        for name, examples in ordered:
            t=time.perf_counter()
            out=stage_generate(query,examples,bool(examples),allow_exact_match=False)
            record(name,r,examples,out,(time.perf_counter()-t)*1000+(retrieve_ms if examples else 0))
        print(f"{i+1}/{len(refs)} development items",flush=True)
    # All results, even negative ones, are recorded. No test evaluation here.
    summary={name:aggregate(rows) for name,rows in records.items()}
    artifact={"status":"development_only","split":"validation_excluding_review_hold","split_hash":hashlib.sha256(manifest_path.read_bytes()).hexdigest(),"train_bank":len(train),"test_used":False,"subset_seed":42,
              "note":"Bank size varies; generator training data is fixed. Latency includes shared full-bank retrieval for RAG calls, not hypothetical reduced-index runtime.",
              "summary":summary,"records":records}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(artifact,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__": main()
