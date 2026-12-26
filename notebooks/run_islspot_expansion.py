"""Source-video-disjoint ISL-Spot expansion. Research-only, no live assets.
The 613 published units had not been model-scored when this split was fixed.
Existing ISLVT and 200 prospective human-reviewed examples stay held out.
"""
from __future__ import annotations
import argparse, csv, gc, hashlib, json, random, re, sqlite3, sys, time, statistics
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
BACKEND=ROOT/"backend"
sys.path[:0]=[str(BACKEND),str(BACKEND/"eval")]
import finetune_t5_context as old
from research_retrieval import normalized,select_context
from metrics_eval import bleu_score,rouge_l_mean
from run_context_selection_pilot import edit_distance

DB=ROOT/".bake-temp/ISL-Spot-source-20261226/annotations.db"
DB_HASH="c62079eb23f91de625c7944cfe95bed25a91eb74ae0c9d88c5ddb4882bcbab46"
RUN=ROOT/".bake-temp/islspot-expanded-20261226"
SPLIT=RUN/"frozen_split.json"
SEED=20261226
def clean(s):return " ".join(str(s).upper().split())
def overlap(a,b):
    sa=set(a.split());sb=set(b.split())
    return a==b or (len(sa|sb)>=3 and len(sa&sb)/len(sa|sb)>=.85)
def screen(rows,held):
    results=[];excluded=[]
    targets=[normalized(r["q"]) for r in held]
    # Preregistered lexical check uses only English inputs, not gloss labels.
    for row in rows:
        q=normalized(row["q"])
        if any(overlap(q,t) for t in targets):
            excluded.append({"id":row["id"],"reason":"exact or >=.85 lexical Jaccard overlap with held out text"})
        else:results.append(row)
    return results,excluded
def prepare():
    assert hashlib.sha256(DB.read_bytes()).hexdigest()==DB_HASH
    c=sqlite3.connect(f"file:{DB.as_posix()}?mode=ro",uri=True)
    assert c.execute("pragma quick_check").fetchone()==("ok",)
    units=c.execute("select id,youtube_id,unit_idx,cap_text from isl_spot_units order by youtube_id,unit_idx").fetchall()
    marks={}
    for uid,od,g in c.execute("select submission_id,ord,gloss from isl_spot_marks order by submission_id,ord"):marks.setdefault(uid,[]).append(g)
    rows=[{"id":f"spot_{i}","group":v,"unit":k,"q":q,"g":clean(" ".join(marks[i])),"source":"ISL-Spot"} for i,v,k,q in units]
    assert len(rows)==613 and len({r["group"] for r in rows})==23
    groups=sorted({r["group"] for r in rows});random.Random(SEED).shuffle(groups)
    group_split={"train":groups[:16],"dev":groups[16:19],"test":groups[19:]}
    assert len(set(sum(group_split.values(),[])))==23
    parts={k:[r for r in rows if r["group"] in gs] for k,gs in group_split.items()}
    # Retain the original project group split. No original val/test rows in train.
    manifest=old.load_splits()["sentences"];sources=old.corpus_pairs()
    ids=[i for i,(s,g) in enumerate(sources) if manifest.get(old.norm(s),{}).get("split")=="train"]
    orig=[]
    for i in ids:
        q,g=sources[i];orig.append({"id":f"orig_{i}","group":f"orig_{i}","q":q,"g":clean(g),"source":"original_anchor"})
    old_families=[]
    with old.AUGMENTED_CSV.open(encoding="utf-8",errors="replace") as f:
        for j,r in enumerate(csv.DictReader(f)):
            q=(r.get("input") or "").strip();g=(r.get("output") or "").strip()
            if q and g:
                chosen=old.assign_source(q,sources)
                if chosen in ids:old_families.append({"id":f"aug_{j}","group":f"orig_{chosen}","q":q,"g":clean(g),"source":"original_augmentation"})
    # The published 78 ISLVT test set (previous comparison) and the 200
    # prospective reviewer inputs are screened out of any new training.
    held=parts["dev"]+parts["test"]+[{"q":s} for s,e in manifest.items() if e["split"] in ("val","test")]
    with (ROOT/".bake-temp/ISLVT_user_supplied_extracted.csv").open(encoding="utf-8-sig",newline="") as f:
        held.extend({"q":r[2]} for r in csv.reader(f) if len(r)==5 and r[1].strip().isdigit() and r[2].strip())
    with (BACKEND/"eval/fresh_test_candidates_20261226.csv").open(encoding="utf-8-sig",newline="") as f:
        held.extend({"q":r["english_input"]} for r in csv.DictReader(f))
    expanded,excluded=screen(parts["train"]+orig+old_families,held)
    new_train=[r for r in expanded if r["source"]=="ISL-Spot"]
    # Use unique source anchors (not augmentations) for retrieval index.
    bank=[r for r in expanded if r["source"]!="original_augmentation"]
    summary={"source_revision":"1f8925a103f489e0785ffe271b4eb7761acce4cc","db_sha256":DB_HASH,
      "license":"CC BY 4.0 annotations; no video use; cite Chaturvedi, Chaturvedi, Dorsey (2026) arXiv:2612.41394",
      "new_protocol":"Source-video split fixed before any ISL-Spot model predictions; 78 ISLVT evaluation pairs and 200 prospective review prompts remain out of training.",
      "seed":SEED,"groups":group_split,"raw_counts":{k:len(v) for k,v in parts.items()},
      "train_counts":{k:sum(r["source"]==k for r in expanded) for k in ("ISL-Spot","original_anchor","original_augmentation")},
      "retrieval_bank":len(bank),"excluded":excluded,"train":expanded,"bank":bank,"dev":parts["dev"],"test":parts["test"]}
    assert not ({r["group"] for r in expanded}&set(group_split["dev"]+group_split["test"]))
    assert len(new_train)>250
    RUN.mkdir(parents=True,exist_ok=True)
    if SPLIT.exists():
        existing=json.loads(SPLIT.read_text(encoding="utf-8"))
        assert existing==summary,"Refusing to change frozen data split"
    else:SPLIT.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("FROZEN",json.dumps({k:summary[k] for k in ("raw_counts","train_counts","retrieval_bank")}),"excluded",len(excluded),flush=True)
    return summary

def pair_contexts(encoder,queries,bank):
    """Single embedding batch; top 40 dense neighbors, excluding own family/video."""
    qtexts=list(dict.fromkeys([r["q"] for r in queries+bank]))
    arr=np.asarray(encoder.encode(qtexts,show_progress_bar=False,batch_size=16),dtype="float32")
    lookup=dict(zip(qtexts,arr))
    b=np.stack([lookup[r["q"]] for r in bank])
    for r in queries:
        dist=np.sum((b-lookup[r["q"]])**2,axis=1)
        pool=[]
        for i in np.argsort(dist):
            e=bank[int(i)]
            if e["group"]==r["group"] or normalized(e["q"])==normalized(r["q"]):continue
            pool.append({"sentence":e["q"],"glosses":e["g"],"similarity":1/(1+float(dist[int(i)])),"id":e["id"],"group":e["group"]})
            if len(pool)==40:break
        yield r,pool

def train(args):
    d=prepare()
    model_dir=RUN/"expanded_checkpoint"
    if model_dir.exists():raise SystemExit("Checkpoint path already exists; preserve it.")
    import torch,rag
    from transformers import AutoModelForSeq2SeqLM,AutoTokenizer
    from peft import LoraConfig,TaskType,get_peft_model
    torch.set_num_threads(2)
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    encoder=rag.get_model()
    rows=[];audit=[]
    for r,pool in pair_contexts(encoder,d["train"],d["bank"]):
        selected=select_context(r["q"],pool)
        rows.append({"input_text":old.bare_prompt(r["q"]),"target_text":r["g"]})
        rows.append({"input_text":old.context_prompt(r["q"],[(e["sentence"],e["glosses"]) for e in selected]) if selected else old.bare_prompt(r["q"]),"target_text":r["g"]})
        audit.append({"query_id":r["id"],"query_group":r["group"],"retrieved":[{"id":x["id"],"group":x["group"]} for x in selected]})
    random.Random(SEED).shuffle(rows)
    (RUN/"training_context_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    val=[{"input_text":old.bare_prompt(r["q"]),"target_text":r["g"]} for r in d["dev"]]
    tokenizer=AutoTokenizer.from_pretrained(old.MODEL_NAME,local_files_only=True)
    model=AutoModelForSeq2SeqLM.from_pretrained(old.MODEL_NAME,local_files_only=True)
    model=get_peft_model(model,LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM,inference_mode=False,r=args.lora_r,lora_alpha=32,lora_dropout=.1,target_modules=["q","v"],bias="none"))
    print("TRAINING",len(rows),"prompt rows",len(val),"dev rows",flush=True)
    old.train_simple(model,tokenizer,rows,val,args,model_dir,{"rows":len(rows)})
    print("TRAIN COMPLETE",flush=True)
    del model,tokenizer;gc.collect()
    # Actual held-out evaluation is a separate process / command.

def agg(records):
    hyps=[r["hypothesis"] for r in records];refs=[r["reference"] for r in records]
    return {"n":len(records),"bleu":bleu_score(hyps,refs)["bleu"],"exact_rate":sum(h==r for h,r in zip(hyps,refs))/len(records),
      "gloss_error_rate":sum(edit_distance(h.split(),r.split()) for h,r in zip(hyps,refs))/sum(len(r.split()) for r in refs),
      "rougeL":rouge_l_mean(hyps,refs)["rougeL_f1_mean"],"mean_ms":statistics.fmean(r["ms"] for r in records)}
def eval_models():
    d=json.loads(SPLIT.read_text(encoding="utf-8"))
    test=d["test"]; assert len({r["group"] for r in test})==4
    import torch,rag
    from transformers import AutoModelForSeq2SeqLM,AutoTokenizer
    from fallback_gloss import fallback_gloss
    torch.set_num_threads(2)
    live_dir=BACKEND/"models/isl_gloss_t5"
    candidate=RUN/"expanded_checkpoint"
    # Raw decoding for both models to allow corpus-specific nonlexical tokens
    # (*P etc.). This is NOT a tested avatar or production decoding path.
    bank_orig=[r for r in d["bank"] if r["source"]=="original_anchor"]
    bank_new=d["bank"]
    encoder=rag.get_model()
    results={"status":"held_out_news_grouped","note":"Raw unconstrained decoding, no direct lookup, source-video-disjoint; not an avatar evaluation. Original and expanded bank sizes differ. RAG ON/OFF comparisons within each model are matched.",
      "split_sha256":hashlib.sha256(SPLIT.read_bytes()).hexdigest(),"test_n":len(test),"test_groups":d["groups"]["test"],"models":{}}
    rules=[]
    for r in test:
        t=time.perf_counter();hyp=clean(fallback_gloss(r["q"]));rules.append({"id":r["id"],"group":r["group"],"reference":r["g"],"hypothesis":hyp,"ms":(time.perf_counter()-t)*1000})
    results["rule"]={"summary":agg(rules),"records":rules}
    for tag,path,bank in [("original",live_dir,bank_orig),("expanded",candidate,bank_new)]:
        pools=list(pair_contexts(encoder,test,bank))


        model=AutoModelForSeq2SeqLM.from_pretrained(str(path),local_files_only=True).eval()
        tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
        records={k:[] for k in ("off","dense","selective","nearest_copy")}
        for r,pool in pools:
            records["nearest_copy"].append({"id":r["id"],"group":r["group"],"reference":r["g"],"hypothesis":clean(pool[0]["glosses"]) if pool else "","ms":0,"context_ids":[pool[0]["id"]] if pool else []})
        for mode in ("off","dense","selective"):
            batch=[]
            for r,pool in pools:
                selected=[] if mode=="off" else (pool[:2] if mode=="dense" else select_context(r["q"],pool))
                assert all(e["group"] not in d["groups"]["test"] for e in selected)
                prompt=old.context_prompt(r["q"],[(e["sentence"],e["glosses"]) for e in selected]) if selected else old.bare_prompt(r["q"])
                batch.append((r,selected,prompt))
            for start in range(0,len(batch),4):
                items=batch[start:start+4]
                data=tok([x[2] for x in items],return_tensors="pt",padding=True,truncation=True,max_length=512)
                t=time.perf_counter()
                with torch.inference_mode(): out=model.generate(**data,max_new_tokens=128,num_beams=2,do_sample=False)
                ms=(time.perf_counter()-t)*1000/len(items)
                hyps=tok.batch_decode(out,skip_special_tokens=True)
                for (r,selected,_),hyp in zip(items,hyps):
                    records[mode].append({"id":r["id"],"group":r["group"],"reference":r["g"],"hypothesis":clean(hyp),"ms":ms,"context_ids":[e["id"] for e in selected]})
            print("SCORED",tag,mode,len(records[mode]),agg(records[mode]),flush=True)
        results["models"][tag]={"bank_size":len(bank),"checkpoint_sha256":hashlib.sha256((path/"model.safetensors").read_bytes()).hexdigest(),"summary":{k:agg(v) for k,v in records.items()},"records":records}
        (RUN/"external_results_partial.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
        del model,tok;gc.collect()
    out=BACKEND/"eval/results/islspot_expansion_grouped_20261226.json"
    if out.exists():raise SystemExit("Refusing to overwrite prior results")
    out.write_text(json.dumps(results,indent=2),encoding="utf-8")
    print("ALL COMPLETE",str(out),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["prepare","train","evaluate"])
    p.add_argument("--epochs",type=float,default=2)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--lr",type=float,default=.0003)
    p.add_argument("--lora-r",type=int,default=8)
    p.add_argument("--max-input",type=int,default=512)
    p.add_argument("--max-target",type=int,default=128)
    p.add_argument("--max-steps",type=int,default=-1)
    args=p.parse_args()
    if args.phase=="prepare":prepare()
    elif args.phase=="train":train(args)
    else:eval_models()
if __name__=="__main__":main()
