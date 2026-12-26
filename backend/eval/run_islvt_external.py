"""Frozen external ISLVT benchmark, from uploaded published spreadsheet.
Do not use its outputs to tune this experiment. Do not call labels expert-adjudicated.
"""
import csv, difflib, hashlib, json, random, re, statistics, sys, time
from pathlib import Path
from metrics_eval import BACKEND_DIR
sys.path.insert(0,str(BACKEND_DIR))
from research_retrieval import normalized,select_context
from run_context_selection_pilot import edit_distance
from run_reviewed_external import evaluate
ROOT=BACKEND_DIR.parent
SOURCE=ROOT/".bake-temp/ISLVT_user_supplied_extracted.csv"
OUT=BACKEND_DIR/"eval/results/islvt_external_20261226.json"
AUDIT=ROOT/".bake-temp/low-resource-context-20261226/selective_36/training_context_audit.json"
CANDIDATE=AUDIT.parent/"checkpoint"
SOURCE_DOI="10.17632/98mzk82wbb.1"
def prepare():
    manifest=json.loads((BACKEND_DIR/"data/splits.json").read_text(encoding="utf-8"))["sentences"]
    known={normalized(s):s for s in manifest}
    with (BACKEND_DIR/"augmented_glosses.csv").open(encoding="utf-8",errors="replace",newline="") as f:
        for row in csv.DictReader(f): known[normalized(row["input"])]=row["input"]
    records=[]; skipped=[]; seen=set()
    with SOURCE.open(encoding="utf-8-sig",newline="") as f:
        for row in list(csv.reader(f))[1:]:
            if len(row)!=5 or not row[1].strip().isdigit() or not row[2].strip() or not row[4].strip(): continue
            ident=row[1].strip();q=row[2].strip();ref=row[4].strip();n=normalized(q)
            if n in known:
                skipped.append({"id":ident,"input":q,"reason":"Exact normalized overlap","matched":known[n]});continue
            if n in seen:
                skipped.append({"id":ident,"input":q,"reason":"Exact duplicate within external data"});continue
            # Predeclared conservative near-duplicate string screen. No outcome/label access for exclusions.
            tokens=set(n.split()); nearest=max(known, key=lambda k:max(difflib.SequenceMatcher(None,k,n).ratio(),len(tokens & set(k.split()))/max(1,len(tokens | set(k.split())))))
            similarity=max(difflib.SequenceMatcher(None,nearest,n).ratio(),len(tokens & set(nearest.split()))/max(1,len(tokens | set(nearest.split()))))
            if similarity>=.85:
                skipped.append({"id":ident,"input":q,"reason":"Near-duplicate >= 0.85","matched":known[nearest],"similarity":similarity});continue
            seen.add(n); records.append({"id":ident,"english":q,"raw_reference":ref,"refs":[" ".join(re.sub(r"[^\w\s'-]"," ",ref.upper()).split())]})
    return manifest,records,skipped
def clean(s):return " ".join(re.sub(r"[^\w\s'-]"," ",str(s).upper()).split())
def bootstrap_gap(off,on):
    a=[int(x["hypothesis"] in x["refs"]) for x in off];b=[int(x["hypothesis"] in x["refs"]) for x in on]
    d=[y-x for x,y in zip(a,b)];rng=random.Random(42)
    boot=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(10000))
    return {"wins":d.count(1),"losses":d.count(-1),"ties":d.count(0),"exact_delta":statistics.fmean(d),"bootstrap_95pct":[boot[250],boot[9749]]}
def main():
    if OUT.exists():raise SystemExit("Refusing to overwrite benchmark")
    manifest,rows,skips=prepare()
    print("INPUT AUDIT",len(rows),"retained",len(skips),"excluded",json.dumps(skips),flush=True)
    assert len(rows)>50
    import torch,rag,gloss_generator
    from main import stage_generate,_normalise_gloss
    from fallback_gloss import fallback_gloss
    torch.set_num_threads(2)
    trained={normalized(s) for s,e in manifest.items() if e["split"]=="train"}
    candidate_bank={normalized(s) for s in json.loads(AUDIT.read_text(encoding="utf-8"))["sources"]}
    assert len(candidate_bank)==36 and candidate_bank<=trained
    models={"original_71":(gloss_generator.MODEL_DIR,trained),"candidate_36":(CANDIDATE,candidate_bank)}
    assert len(trained)==71 and {normalized(s) for s in rag.load_index_sentences()}==trained
    result={"source_doi":SOURCE_DOI,"source_origin":"User uploaded publisher XLSX, extracted via Library; not separately native-signer adjudicated",
      "source_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),"n":len(rows),"excluded":skips,
      "policies":"Exclude exact or near duplicates >= .85 versus full existing mapping and augmented inputs before inference. Reference gloss uppercase, whitespace and punctuation normalization only; no correction of source typos. Original model 71 sources; validation-selected 36-source candidate uses matched bank, exact shortcuts disabled.","models":{}}
    # Cache retrieval once across identical queries (no test sentences added to bank).
    pools={}
    for row in rows:
        t=time.perf_counter(); pool=rag.search(row["english"],top_k=71)
        assert len(pool)==71 and all(normalized(e["sentence"]) in trained for e in pool)
        pools[row["id"]]=(pool,(time.perf_counter()-t)*1000)
    rules=[]
    for row in rows:
        t=time.perf_counter();o=_normalise_gloss(fallback_gloss(row["english"]),row["english"],keep_fingerspelled_amplifiers=True)
        rules.append({**row,"hypothesis":clean(o),"ms":(time.perf_counter()-t)*1000,"method":"rule"})
    result["rule"]={"summary":evaluate(rules),"records":rules}
    for tag,(model,bank) in models.items():
        assert model.exists()
        gloss_generator.MODEL_DIR=model;gloss_generator.reset_model_state()
        assert gloss_generator.supports_context_prompt() and gloss_generator.load_model()
        stage_generate("warm up",[],False,allow_exact_match=False)
        cases={k:[] for k in ["off","dense","selective"]}
        rng=random.Random(42)
        for i,row in enumerate(rows):
            pool,ms=pools[row["id"]];pool=[p for p in pool if normalized(p["sentence"]) in bank]
            assert len(pool)==len(bank)
            variants=[("off",[]),("dense",pool[:2]),("selective",select_context(row["english"],pool))]
            rng.shuffle(variants)
            for mode,examples in variants:
                t=time.perf_counter()
                o=stage_generate(row["english"],examples,bool(examples),allow_exact_match=False)
                assert o["method"] not in ("direct_lookup","rag")
                cases[mode].append({**row,"hypothesis":clean(o["glosses"]),"ms":(time.perf_counter()-t)*1000+(ms if mode!="off" else 0),"method":o["method"],"examples":[e["sentence"] for e in examples]})
            if (i+1)%10==0:print(tag,i+1,"of",len(rows),flush=True)
        result["models"][tag]={"checkpoint_sha256":hashlib.sha256((model/"model.safetensors").read_bytes()).hexdigest(),"bank_size":len(bank),"summary":{k:evaluate(v) for k,v in cases.items()},"paired_selective_vs_off":bootstrap_gap(cases["off"],cases["selective"]),"records":cases}
        print(tag,json.dumps(result["models"][tag]["summary"]),flush=True)
        # Intermediate output includes all completed conditions; final artifact only after both complete.
        (OUT.parent/(OUT.stem+"_partial.json")).write_text(json.dumps(result,indent=2),encoding="utf-8")
    OUT.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("ALL COMPLETE",OUT,flush=True)
if __name__=="__main__":main()
