"""Isolated, grouped low-resource training pilot. Never writes live model or references.
Offline cache only. Fixed budgets, exact shortcuts disabled, validation only.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, random, sys, time, gc
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"backend"))
sys.path.insert(0,str(ROOT/"backend"/"eval"))
import finetune_t5_context as old
from research_retrieval import normalized, select_context
from metrics_eval import load_refs
from run_context_selection_pilot import aggregate

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=float,default=2)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--sizes",nargs="+",type=int,default=[18,36,71])
    p.add_argument("--lr",type=float,default=0.0003)
    p.add_argument("--lora-r",type=int,default=8)
    p.add_argument("--max-input",type=int,default=256)
    p.add_argument("--max-target",type=int,default=64)
    p.add_argument("--max-steps",type=int,default=-1)
    p.add_argument("--random-control",action="store_true",help="Also train matching random-context model at smallest budget")
    args=p.parse_args()
    out=args.out.resolve()
    assert out.is_relative_to(ROOT/".bake-temp"),"Candidate output must stay outside live model path"
    if out.exists(): raise SystemExit("Refusing to overwrite existing experiment")
    out.mkdir(parents=True)
    import torch
    from transformers import AutoModelForSeq2SeqLM,AutoTokenizer
    from peft import LoraConfig, TaskType, get_peft_model
    import rag, gloss_generator
    from main import stage_generate
    torch.set_num_threads(2)
    manifest=old.load_splits()["sentences"]
    sources=old.corpus_pairs()
    indices=[i for i,(s,g) in enumerate(sources) if manifest.get(old.norm(s),{}).get("split")=="train"]
    assert len(indices)==71
    random.Random(args.seed).shuffle(indices)
    holds={normalized(q) for q in (ROOT/"backend/eval/review_hold.txt").read_text(encoding="utf-8").splitlines()}
    val=[r for r in load_refs() if manifest.get(old.norm(r["sentence"]),{}).get("split")=="val" and normalized(r["sentence"]) not in holds]
    assert len(val)==14
    # Assign augmented families using the original source assignment; ambiguous
    # rows are dropped, and only the selected train families are used.
    families={i:[sources[i]] for i in indices}
    with old.AUGMENTED_CSV.open(encoding="utf-8",errors="replace") as f:
        for r in csv.DictReader(f):
            q=(r.get("input") or "").strip();g=(r.get("output") or "").strip()
            if q and g:
                i=old.assign_source(q,sources)
                if i in families: families[i].append((q,g))
    encoder=rag.get_model()
    # Embeddings for training data and validation queries only: never read
    # test references or put test inputs in the training/index.
    texts=sorted({q for fs in families.values() for q,_ in fs}|{r["sentence"] for r in val})
    vectors=np.asarray(encoder.encode(texts,show_progress_bar=False),dtype="float32")
    by_text=dict(zip(texts,vectors))
    def candidates(q,ids,exclude=None):
        rows=[]
        for i in ids:
            if i==exclude: continue
            s,g=sources[i]
            d=float(np.sum((by_text[q]-by_text[s])**2))
            rows.append({"sentence":s,"glosses":g,"similarity":1/(1+d)})
        return sorted(rows,key=lambda x:-x["similarity"])
    results={}
    configs=[(n,"selective") for n in args.sizes]
    if args.random_control: configs.insert(0,(min(args.sizes),"random"))
    for size,strategy in configs:
        ids=indices[:size]; assert len(ids)==size
        run=f"{strategy}_{size}"
        print("START",run,flush=True)
        rng=random.Random(args.seed)
        train_rows=[]
        used=[]
        for i in ids:
            for q,g in families[i]:
                train_rows.append({"input_text":old.bare_prompt(q),"target_text":g})
                pool=candidates(q,ids,exclude=i)
                selected=(rng.sample(pool,min(2,len(pool))) if strategy=="random" else select_context(q,pool))
                # Preserve two rows even when retrieval abstains: same budget.
                prompt=old.context_prompt(q,[(e["sentence"],e["glosses"]) for e in selected]) if selected else old.bare_prompt(q)
                train_rows.append({"input_text":prompt,"target_text":g})
                used.append({"source_id":manifest[old.norm(sources[i][0])]["source_id"],"query":q,"contexts":[e["sentence"] for e in selected]})
        rng.shuffle(train_rows)
        val_rows=[{"input_text":old.bare_prompt(r["sentence"]),"target_text":r["reference"]} for r in val]
        stats={"rows":len(train_rows),"train_sources":size,"strategy":strategy,"seed":args.seed}
        work=out/run
        work.mkdir()
        (work/"training_context_audit.json").write_text(json.dumps({"stats":stats,"sources":[sources[i][0] for i in ids],"contexts":used},indent=2),encoding="utf-8")
        random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
        tokenizer=AutoTokenizer.from_pretrained(old.MODEL_NAME,local_files_only=True)
        model=AutoModelForSeq2SeqLM.from_pretrained(old.MODEL_NAME,local_files_only=True)
        model=get_peft_model(model,LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM,inference_mode=False,r=args.lora_r,lora_alpha=32,lora_dropout=0.1,target_modules=["q","v"],bias="none"))
        model_dir=work/"checkpoint"
        old.train_simple(model,tokenizer,train_rows,val_rows,args,model_dir,stats)
        del model,tokenizer
        gc.collect()
        gloss_generator.MODEL_DIR=model_dir
        gloss_generator.reset_model_state()
        assert gloss_generator.load_model()
        records={"off":[],"dense":[],"selective":[]}
        for j,r in enumerate(val):
            q=r["sentence"]; pool=candidates(q,ids)
            cases=[("off",[]),("dense",pool[:2]),("selective",select_context(q,pool))]
            if j%2:cases.reverse()
            for name,examples in cases:
                start=time.perf_counter()
                o=stage_generate(q,examples,bool(examples),allow_exact_match=False)
                assert o["method"] not in {"direct_lookup","rag"}
                records[name].append({"sentence":q,"reference":r["reference"],"hypothesis":o["glosses"],"method":o["method"],"ms":(time.perf_counter()-start)*1000,"context":[e["sentence"] for e in examples]})
        results[run]={"stats":stats,"summary":{name:aggregate(rows) for name,rows in records.items()},"records":records}
        (out/"results.json").write_text(json.dumps({"status":"development_only","epochs":args.epochs,"test_used":False,"seed":args.seed,"results":results},indent=2),encoding="utf-8")
        print("COMPLETE",run,json.dumps(results[run]["summary"]),flush=True)
        gloss_generator.reset_model_state();gc.collect()
    print("ALL COMPLETE",flush=True)
if __name__=="__main__": cli()
