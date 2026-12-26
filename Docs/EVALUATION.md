# Evaluation â€” measured results

Every number here was produced on this machine on 2026-12-03. Nothing is
estimated, projected, or copied from the earlier (leaky) result files.
Reproduction commands are at the bottom.

## Environment

| Item | Value |
|---|---|
| CPU | AMD Ryzen 5 7535HS, 6 cores / 12 threads |
| RAM | 13.3 GB |
| GPU | none (`torch 2.14.1+cpu`, `cuda.is_available() == False`) |
| Python | 3.12.15 (`backend/.venv`) |
| Transformers | 5.20.1 |
| STT | faster-whisper `large-v3-turbo` |
| MT | `Helsinki-NLP/opus-mt-hi-en` |
| Embeddings | `sentence-transformers` `all-MiniLM-L6-v2` (mean-pool + L2) |
| Gloss model | `google/flan-t5-small` + LoRA (retrained here) |

During the retrain, HuggingFace `datasets` could not import on this machine
(pyarrow `_dataset` DLL blocked by an Application Control policy), so training
used the script's dependency-free `--simple` loop (plain tensors, no
`datasets`/`accelerate`). The block later lifted: on 2026-12-03
`sentence-transformers`, `datasets` 5.2.0 and `pyarrow.dataset` all import
again, and the live pipeline loads the real `SentenceTransformer`
(`/api/health` â†’ `embedding_encoder: sentence-transformers`). The ablation is
encoder-independent: both encoders were run on the same three probes and
produced **bit-identical 384-d vectors** (`max_abs_diff 0.0`, cosine 1.0), so
the fallback and the package return the same neighbours from the same weights.

## 1. Split and leakage

`backend/data/splits.json` is a group-aware split over the 101 corpus sentences:
near-duplicate paraphrase groups are unioned first, then split deterministically
with seed 42.

| Split | Sentences |
|---|---|
| train | 71 |
| val | 15 |
| test | 15 |

The live FAISS index is built from **train only**:

```
index size 71   split train   manifest digest recorded
index overlap with test: 0      index subset of train: True
```

A test sentence cannot be retrieved, so its reference gloss cannot be handed
back as a "prediction". The old result files reported `recall_at_1 = 1.0`
precisely because the index contained every evaluation sentence; those numbers
are not comparable and are superseded.

## 2. Retrained checkpoint

One checkpoint learns both prompt forms, so RAG ON and RAG OFF use the same
weights and same decoding and differ only in whether the retrieved block is in
the prompt.

| Item | Value |
|---|---|
| Training rows | 644 (322 bare + 322 context) |
| Train sources | 71 sentences |
| Paraphrases kept | 251 (ambiguous paraphrases dropped, not leaked) |
| Epochs | 6 |
| Batch size | 16 |
| Learning rate | 3e-4 |
| LoRA | r=8, alpha=32, q/v, 344,064 trainable of 77,305,216 (0.445%) |
| Prompt tokens | p50 41 / p95 62 / max 68 (max_input 96, no truncation) |
| train_loss | 1.8132 |
| eval_loss (val split) | 1.4533 |
| Wall clock | ~30 min on CPU (~4 s/step) |
| Marker | `prompt_format=context_v1` present |

`backend/models/isl_gloss_t5/` holds this checkpoint;
`backend/models/isl_gloss_t5_legacy/` keeps the previous bare-prompt model;
`isl_gloss_t5.zip` was rebuilt from the new directory.

## 3. Faithfulness and grounded decoding

Three mechanisms, applied identically to both arms:

1. **Token containment + multiplicity** (`gloss_tokens_in_input`). Rejects a
   generation that contains a word absent from the input, or repeats a word more
   often than the input has it. Canonical ISL signs count as grounded, so
   `HELLO â†’ NAMASTE` is accepted; `HAPPY`/`DUPLICATE I` are rejected.
2. **Content coverage** (`gloss_preserves_content`, floor 0.5). Rejects a
   truncation that only reuses real input words. Function words ISL omits are
   ignored and a light stem matches base forms. Dropping negation is always
   rejected.
3. **Grounded constrained decoding** (`gloss_generator._grounded_prefix_fn`).
   The model still decodes token by token with its own probabilities and the
   retrieved context, but a prefix trie masks the vocabulary to source-grounded
   words, their canonical ISL signs, and pronoun variants (`your â†’ you`). It
   blocks repeating a word and withholds EOS until the source's content signs
   appear. This stopped the flan-t5-small checkpoint inventing unspoken
   concepts (`"hello how are you"` â†’ `HAPPY/HI`), which previously forced the
   pipeline into `word_by_word` for common sentences.

When a generation is still rejected, the pipeline falls back to the faithful
word-by-word path and labels the method `word_by_word`. On the held-out slices
this happens once: `"now onwards he will never hurt you"` is rejected by the
guards under RAG ON and falls back, and the fallback output matches its
reference exactly. Every other ON sentence takes the real `t5_context` path.

The prompt uses at most `MAX_CONTEXT_EXAMPLES = 2` retrieved pairs, the shape
the checkpoint was trained on (`CONTEXT_EXAMPLES = 2` in
`notebooks/finetune_t5_context.py`, matching Slide 13's "2â€“3 retrieved
examples"). `top_k` still controls how many neighbours are retrieved and shown
as evidence; it cannot change the prompt once it is â‰¥ 2, which is why the
sweep below is identical at k = 2, 3 and 5.

## 4. Controlled RAG ON/OFF ablation

Protocol: held-out sentences only, `allow_exact_match=false` (no deterministic
corpus lookup, no legacy curated shortcut), same checkpoint in both conditions,
both stages warmed before timing, `top_k` swept. References are the reviewed
`corrected_gloss` entries in `eval/references.csv`.

### Test split (n = 15)

| top_k | Condition | Exact | BLEU | ROUGE-L | Coverage |
|---|---|---|---|---|---|
| 2 | RAG ON | 0.933 (14/15) | 88.70 | 0.9867 | 1.000 |
| 2 | RAG OFF | 0.933 (14/15) | 88.70 | 0.9867 | 1.000 |
| 3 | RAG ON | 0.933 (14/15) | 88.70 | 0.9867 | 1.000 |
| 3 | RAG OFF | 0.933 (14/15) | 88.70 | 0.9867 | 1.000 |
| 5 | RAG ON | 0.933 (14/15) | 88.70 | 0.9867 | 1.000 |
| 5 | RAG OFF | 0.933 (14/15) | 88.70 | 0.9867 | 1.000 |

Paired BLEU delta: **0.00 at every k**. With the 2-pair prompt cap, all three k
values feed the model the same two examples; the ON hypotheses are byte-identical
to the k = 3 run (verified against `rag_ablation_k2.json` / `rag_ablation_k5.json`),
and ON and OFF produce identical glosses on all 15 test sentences.

### Held-out test + validation (n = 30, k = 3)

The validation split was used only to report loss, never to select weights
(the `--simple` loop has no early stopping), so it is held out too.

| Condition | Exact | BLEU | ROUGE-L | Coverage |
|---|---|---|---|---|
| RAG ON | 0.967 (29/30) | 93.23 | 0.9933 | 1.000 |
| RAG OFF | 0.967 (29/30) | 93.23 | 0.9933 | 1.000 |

Paired BLEU delta **0.00**, with identical glosses on all 30 held-out sentences.

### Per-stage latency (warm, k = 3)

| Stage | n=15 ON | n=15 OFF | n=30 ON | n=30 OFF |
|---|---|---|---|---|
| Retrieval | 16.4 ms | 0.0 ms | 16.2 ms | 0.0 ms |
| Generation | 443.0 ms | 414.6 ms | 433.9 ms | 414.2 ms |
| Gloss â†’ animation | 0.9 ms | 0.3 ms | 0.6 ms | 0.3 ms |
| **Total (mean)** | **460.3 ms** | **414.8 ms** | **450.7 ms** | **414.5 ms** |

RAG ON costs roughly 35â€“45 ms per sentence: the retrieval call plus the longer
context prompt.

### Which path produced the output

| Slice | ON methods | OFF methods |
|---|---|---|
| test (15), k = 2 | t5_context 14, word_by_word 1 | t5 15 |
| test (15), k = 3 | t5_context 14, word_by_word 1 | t5 15 |
| test (15), k = 5 | t5_context 14, word_by_word 1 | t5 15 |
| held-out (30), k = 3 | t5_context 29, word_by_word 1 | t5 30 |

The one `word_by_word` case is the guarded fallback described above, not a
missing model call or a silent lookup: the model ran, its output was rejected,
and the labelled rule-based path reproduced the reference exactly.

### Why the context still does not improve the score

1. **The bare prompt already resolves the slice.** Grounded decoding plus the
   canonical grammar produce 14/15 correct with no retrieved block. There is
   almost no headroom for context to fill.
2. **Weak neighbours.** With 71 training sentences, top-1 similarity averages
   about 0.50 over the held-out set; only a few probes clear 0.60. The retrieved
   pairs are loose, so they mainly reinforce ordering the model already picks.
3. **The remaining error is clause ordering.** `"i am fine. thank you sir"` â†’
   the model emits the three clauses in a different order under both arms. The
   current grammar treats `THANK YOU` as one opaque sign and does not reorder
   across clause boundaries; retrieved examples at ~0.46 similarity do not fix
   it.

**Conclusion:** the context-augmented architecture is real and verifiable, and
now always exercises the neural path, but on this corpus and CPU budget it gives
**no exact-match or BLEU improvement** and costs ~40 ms. Reported as a negative
result rather than tuned into a positive one.


## 5. Human ratings (mechanism, no scores yet)

BLEU cannot judge sign grammar, so Slide 13's evaluation stage pairs it with
reviewer ratings. The running system now stores them: `POST /api/ratings`
writes the 1â€“5 score together with the exact glosses, method and RAG condition
that were judged, and the result panel shows the same control.
`GET /api/ratings/summary` reports the count and mean overall and by RAG
condition.

The table is intentionally **empty**: no reviewer has scored a translation yet,
so this document reports no rating numbers. The widget never pre-fills a score,
and nothing is written until a reviewer clicks one. Once ratings exist, the
summary endpoint is their single source; no value here is estimated.

## 6. Retrieval quality (train-only index)

`eval/run_retrieval_eval.py`, 12 probes, extractive threshold 0.75:

| Metric | Value |
|---|---|
| Recall@1 | 0.7143 (5/7 expected probes) |
| Recall@3 | 0.7143 |
| Admission accuracy | 0.8333 (10/12) |

The two misses are correct-by-design: `"i need some water"` â†’ `i need water` and
`"can you please repeat that"` â†’ `can you repeat that please` are **test-split**
sentences, no longer retrievable. Both were trivial "hits" before.

## 7. Known limitations

- n = 30 held out. Enough to rule out a large gain, not enough for a small one.
  No significance claim is made.
- The two arms produce identical text on all 30 held-out sentences, so the
  quality comparison cannot separate them; only latency does.
- Grounded constrained decoding is a faithfulness guard, not a retrieval
  benefit: it ensures RAG ON is a real translation, but it also narrows the
  output space enough that retrieved context rarely changes the result.
- CPU-only checkpoint. A GPU run with more epochs or a larger base model is
  untested and not assumed to help.
- Animation coverage is 1.0 for the canonical gloss sequences of the 101-sentence
  corpus (every token resolves to a baked clip); that says nothing about motion
  correctness.
- Hand-landmark accuracy is measured separately: FreiHAND ground truth plus an
  in-domain coverage/consistency audit in `Docs/MEDIAPIPE_ACCURACY.md`. The ISL
  corpus has no landmark annotations, so no "accuracy on ISL" number is claimed.
- No human fluency ratings have been collected yet. The capture path is live
  (`/api/ratings`), but the table is empty, so the qualitative half of Slide
  13's evaluation is a mechanism, not a result.
- The system is an assistive prototype, not a replacement for a certified ISL
  interpreter.

## 8. Reproduce

On this machine `backend\.venv\Scripts\python.exe` cannot start (Application
Control blocks the launcher), so the recorded runs used the uv CPython 3.12.15
with `PYTHONPATH=D:\FY PROJECT\backend\.venv\Lib\site-packages`. The commands
below are the equivalent venv form.

```powershell
cd backend

# split (deterministic)
.venv\Scripts\python.exe build_splits.py

# retrain (CPU; drop --simple where pyarrow imports)
.venv\Scripts\python.exe ..\notebooks\finetune_t5_context.py `
  --simple --epochs 6 --batch-size 16 --max-input 96 --max-target 32 `
  --out models\isl_gloss_t5_context

# controlled ablation
.venv\Scripts\python.exe eval\run_rag_ablation.py --top-k 3
.venv\Scripts\python.exe eval\run_rag_ablation.py --split test+val --top-k 3
.venv\Scripts\python.exe eval\run_rag_ablation.py --top-k 2 --out eval\results\rag_ablation_k2.json
.venv\Scripts\python.exe eval\run_rag_ablation.py --top-k 5 --out eval\results\rag_ablation_k5.json

# retrieval
.venv\Scripts\python.exe eval\run_retrieval_eval.py
```

Backend suite at the time of writing: **264 passed, 0 failed**. Frontend: **41 passed** (8 files).




## Re-evaluation — 2026-12-26 production QA runtime

The patched Docker QA backend was evaluated through the actual translation API,
with top_k=3 and allow_exact_match=false in both conditions. The 30 original
held-out test+validation sentences were paired, with alternating ON/OFF order.
Every retrieved example was checked against the normalized training-split
manifest (no held-out sentence was retrieved). References remain provisional:
review_hold.txt contains five entries, one in the combined 30; none in strict test.

| Slice | RAG ON BLEU | RAG OFF BLEU | Exact ON/OFF | Identical outputs |
|---|---:|---:|---:|---:|
| Strict test (15) | 83.31 | 83.31 | 12/15 (80%) | 15/15 |
| Test + validation (30) | 91.38 | 91.38 | 27/30 (90%) | 30/30 |
| Combined excluding review hold (29) | 91.29 | 91.29 | 26/29 (89.66%) | 29/29 |

Combined ROUGE-L F1: 0.9885 both modes. Mean end-to-end HTTP latency:
1.708 s ON vs 1.428 s OFF (shared local CPU/Docker deployment; unlike the
previous internal stage timings, these include API overhead and are not directly
comparable). RAG ON used t5_context for 29 sentences and guarded fallback once;
OFF used t5 for all 30. The context did not improve output in this evaluation.

Three exact-match discrepancies (both conditions): INTO, ONWARDS and SIR were
omitted. These require analysis and independent ISL review rather than
blindly editing references or optimizing the same held-out set.

Artifact: backend/eval/results/rag_ablation_production_20261226.json.

These new measurements supersede the December 3 numbers for the current
production runtime; historical results remain above for comparison. BLEU is a
gloss-text metric, not a claim about signing comprehension or mesh quality.
