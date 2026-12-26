# ISL retrieval research: Dec 26 development investigation

## Design and integrity

The existing 101 sentence mapping, source split, production checkpoint, FAISS
index, existing test results, avatar and synopsis are unchanged. Only the
14 validation examples not listed in review_hold were used for new scoring.
References are existing corpus glosses transformed by project grammar rules,
with manual corrections where recorded; they are not a fully independent
native-signer gold set. Do not use these results as a claim of state of the art.

The live checkpoint was originally trained with random context examples. An
experimental selector combines MiniLM similarity, content-word overlap and
structural compatibility (question, polarity, temporal terms). It filters
opposite-polarity, duplicate and very weak examples, and can abstain.
Four unit tests passed. No test labels, reference-specific overrides, or
checkpoint edits are used in the selector. It is not deployed.

### Existing model, variable retrieval BANK size (not model training size)

14 validation examples: normalized rule baseline, bare FLAN-T5, dense retrieval
and selective retrieval at 18/36/71 source-vector budgets all reached BLEU
100 and 14/14 exact. Strong ceiling/reference circularity means this cannot
prove a RAG translation improvement.

At full bank size, dense retrieval returned 6/28 opposite-polarity examples and
12/28 different-question-type examples. Selective retrieval reduced these
heuristic mismatches to 0/28 and 2/28, respectively. This is a measurable
context-selection property, not independent semantic relevance or user benefit.

### Actual training-data budget study

Separate models initialized from cached FLAN-T5-small, LoRA rank 8, 2 epochs,
batch 16, fixed seed 42; nested group-aware source subsets, same source
families per matching budget, no held-out rows in training/context. Same
checkpoint and decoding for the three inference conditions in each row.
One seed/short run, no formal significance claim. Validation only.

| Training context | Train sources / prompt rows | Bare BLEU | Dense RAG BLEU | Selective RAG BLEU | Bare / selective exact |
|---|---:|---:|---:|---:|---:|
| Random | 18 / 162 | 84.49 | 92.77 | 97.65 | 10/14 to 13/14 |
| Selective | 18 / 162 | 84.49 | 90.25 | 90.25 | 10/14 to 10/14 |
| Selective | 36 / 330 | 89.11 | 89.39 | 100.00 | 12/14 to 14/14 |
| Selective | 71 / 644 | 89.11 | 88.27 | 88.27 | 12/14 to 12/14 |

Paired exact improvement for selective_36: 2 wins, 0 losses, 12 ties;
exploratory paired bootstrap (10k resamples, seed 42) 95% percentile interval
0–35.7 percentage points. Random_18: 3 wins, no losses, 11 ties, 0–42.9pp.
Other selective conditions have one win/one loss. Results are heterogeneous,
and the rule baseline has 100 BLEU. Do not cherry-pick 36-source results.

Results files:
- backend/eval/results/context_selection_dev_20261226.json
- backend/eval/results/low_resource_training_dev_20261226.json
- Local separate candidate checkpoints and context audits: .bake-temp/low-resource-context-20261226/
- The existing production results file remains untouched.

## Independent validation and corpus expansion

backend/eval/fresh_test_candidates_20261226.csv contains 200 newly authored,
unscored input sentences, 20 each in 10 phenomena. Normalized exact-duplicate
screened against the 101 sources and existing augmented inputs. Original
SHA256: afe2aed870e2f6e8b7dd5e6410237d3409bbbf1b9f7e703ea2f220f517656976.
These are candidate English inputs, NOT verified ISL references. Do not
train on them, index them, tune to their answers, or inspect model outputs
before independent annotation. Before locking, review semantic near-duplicates
and regional dialect suitability; retain a transparent exclusion log.

Give two fluent ISL reviewers the English inputs alone. Ask them to independently
write a valid manual gloss order, alternative valid gloss if applicable, and
nonmanual/spatial/lexical notes, without seeing rules or model results. Resolve
disagreements by a third reviewer (or consensus); record consent and reviewer
qualifications privately. Only mark rows approved after adjudication. Preserve
both original labels, any accepted alternatives, and a dated hash of the final
file. Do not apply the project's grammar canonicalizer to gold labels.

Separate from this held-out file, consider the public **ISLVT** dataset
(Waghmare & Deshpande, 2024, https://doi.org/10.17632/98mzk82wbb.1, CC BY 4.0).
The publisher lists 76 English-Marathi-ISL gloss pairs in the 15 KB spreadsheet
marathi-English_ISLgloss1.xlsx. The download was blocked by the site, so no rows
were imported. Request the spreadsheet or retrieve normally; verify annotation
language, quality, licence and exact/near-duplicate groups; decide whether to
reserve the entire external source as a benchmark or split by groups before
any use. Do not use the same examples as both training and independent test.
SanketVaani-1K (https://doi.org/10.1145/3774521.3774576) is another promising
published corpus; dataset download/access and terms not confirmed.

## Reproducible next steps

```powershell
cd backend
.venv\Scripts\python.exe eval/run_context_selection_pilot.py --out eval/results/NEW_RUN.json
```

Use a new unique output path. Training command from project root:
```powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:OMP_NUM_THREADS='2'
backend\.venv\Scripts\python.exe notebooks/run_context_low_resource.py --out .bake-temp/NEW_CANDIDATES --epochs 2 --sizes 18 36 71 --random-control
```

Before selecting candidate for external evaluation, preregister checkpoint,
retrieval-bank sources, seed, model/selector hashes, inference limits and
primary outcome. The experimental candidate must be evaluated with the
*same bank* it was trained with for a budget-matched low-resource claim;
the external runner currently uses the full 71-source bank and thus measures
retrieval augmentation with external knowledge, not matched training budgets.
Use independent reviewed CSV copied from the pending candidate file.
```powershell
cd backend
.venv\Scripts\python.exe eval/run_reviewed_external.py --reviewed REVIEWED.csv --candidate FROZEN_CHECKPOINT --out eval/results/NEW_EXTERNAL.json
```

The runner refuses missing/pending reference labels, duplicate original or
augmented inputs, and direct lookup; reference spelling/whitespace only is
normalized. Exact match accepts an alternate approved reference; BLEU uses
two reference streams, and errors use minimum edit distance. Add paired
confidence intervals and stratified phenomenon results with final analysis.

For avatar study, show blinded, randomized videos for the same inputs (rule,
bare, RAG dense, RAG selective) rendered with identical Unity settings.
Ask fluent Deaf ISL users to describe the meaning *before* showing them the
English input; score semantic accuracy, then separately rate fluency,
naturalness and handshape/orientation on 1–5 anchored scales. Include consent,
regional variant, repeated-measure design, inter-rater agreement, and disclose
failure cases. Do not collect personal identifiers unnecessary for research.
No external contact, human ratings or actual deployment changes were made.

**Research question:** when a truly low-resource gloss generator must translate
unseen inputs, does retrieval of relevant annotated ISL sentence-gloss
examples improve meaning preservation compared with the same generator
without context? A result on 14 rule-normalized validation items supports
further testing, but cannot resolve this question.

## External ISLVT benchmark — Dec 26, 2026

The user supplied the published ISLVT spreadsheet (Waghmare & Deshpande,
2024, DOI https://doi.org/10.17632/98mzk82wbb.1, CC BY 4.0). Actual sheet
contained 78 numbered English/ISL gloss pairs, with gaps in numbering.
We extracted the published rows without rewriting labels, normalized case,
whitespace and punctuation only, and screened against existing corpus and
augmentation (exact normalized and >=0.85 string/token overlap; zero
excluded). We additionally report a prespecified sensitivity excluding ID 1
("hello how are you"), a plausible paraphrase of a known source phrase.
No external inputs inserted into training or FAISS; direct/curated lookup
disabled in all model conditions. Frozen original 71-source checkpoint and
development-selected 36-source candidate with matched 36-source bank.
All 78 distinct IDs accounted for in every condition.

| Model / condition | BLEU | Exact match | Gloss error rate |
|---|---:|---:|---:|
| Rule only | 12.02 | 22/78 (28.21%) | 52.36% |
| Original 71, OFF | 11.24 | 21/78 (26.92%) | 53.54% |
| Original 71, dense | 11.74 | 22/78 (28.21%) | 52.76% |
| Original 71, selective | 11.74 | 22/78 (28.21%) | 52.76% |
| Candidate 36, OFF | 12.42 | 22/78 (28.21%) | 52.36% |
| Candidate 36, dense | 12.36 | 22/78 (28.21%) | 51.97% |
| Candidate 36, selective | 12.51 | 22/78 (28.21%) | 51.97% |

Original selective vs OFF: one exact-match win (DOG PET ANIMAL instead
of PET ANIMAL DOG), zero losses, 77 ties; exact delta +1.28pp, paired
nonparametric bootstrap 95% percentile interval 0.00 to +3.85pp.
Candidate selective vs OFF: zero exact-match wins/losses, 78 ties; output
changed on two rows (one pronoun restored; another omitted). Both candidate
RAG modes had slightly lower GER than OFF but no gain in exact matches.
No demonstrated statistical or general practical superiority.

Sensitivity excluding the potentially overlapping greeting, n=77:
rule 12.02 BLEU/28.57% exact/52.59% GER; original OFF 11.24/27.27%/53.78%,
dense and selective 11.75/28.57%/52.99%; candidate OFF 12.43/28.57%/52.59%,
dense 12.37/28.57%/52.19%, selective 12.52/28.57%/52.19%. The conclusion
remains unchanged.

Important limitations: source spelling inconsistencies (e.g. "familly",
"marraige", "watring"), fused words, and regional/annotation conventions
(e.g. HELLO vs NAMASTE) affect literal metrics. Rows have published
reference labels, not new expert adjudication; BLEU and GER are not semantic
accuracy. Original system performed substantially worse on the external
dataset than on its small rule-normalized development set. Independent
external evaluation is evidence of limited generalization, not an excuse
to rewrite labels to increase metrics; retain the original data untouched.

Reproduction: backend/eval/run_islvt_external.py with the user-supplied file's
unmodified extracted CSV in .bake-temp/ISLVT_user_supplied_extracted.csv,
cached offline models, seed 42; final artifact
backend/eval/results/islvt_external_20261226.json. No production changes.
Further improvement should use separately annotated additional training
corpora and a new blind test, not tune on these external test outcomes.

## Source-disjoint ISL-Spot expansion (new predeclared experiment)
Before any predictions were generated on the 613 ISL-Spot units, the user requested additional training and accepted a new video-grouped protocol. The full published source archive remains intact. The new protocol supersedes the proposed whole-corpus test for this experiment only. We do not claim the training units are unseen. Source: Chaturvedi, Chaturvedi, Dorsey (2026), Every Sign Counts, arXiv:2612.41394. https://huggingface.co/datasets/sc0072/every-sign-counts, revision 1f8925a103f489e0785ffe271b4eb7761acce4cc, annotations CC BY 4.0. Downloaded only annotations.db (SHA256 c62079eb23f91de625c7944cfe95bed25a91eb74ae0c9d88c5ddb4882bcbab46); no video use.

Frozen split seed 20261226: 16 train source videos/374 units, 3 validation videos/84 units, 4 completely disjoint test videos/155 units. Frozen manifest SHA256 675ef7464cd857e336d89bf075a9ec85893e87802cfce7b829a9ff9e6437580e. The 78 ISLVT cases, original internal validation/test inputs and 200 prospective human-reviewed prompts were screened out of training via exact or >=.85 token Jaccard overlap (zero exclusions by this screen). This does not guarantee semantic near-duplicate absence. Retaining 71 original source training pairs and 251 inherited provisional augmentations gives 445 published/repository anchors plus 251 augmentations; expanded retrieval bank 445 anchors. No test source video in expanded train or retrieval bank; training retrieval excludes own family/source video. Preserve literal lexical and nonlexical gloss markers; no test-reference modifications.

Candidate: separate cached FLAN-T5-small initialized from base, LoRA rank 8, two epochs, batch 8, seed 20261226, max input 512/output 128. Bare and selectively retrieved context forms per train row; fixed epoch count, development loss for diagnostics. Evaluate the frozen original and new candidate on identical 155 held-out units using raw unconstrained deterministic 2-beam decoding, cap 128 tokens, no exact match or rule-based canonicalizer. Compare rule-only, nearest-copy, dense and selective retrieval, OFF; within each model banks fixed and decoding identical. This research raw protocol does not certify live avatar correctness; extra gloss markers may not be renderable. News subtitle alignment and limited source-video diversity are limitations. Report corpus BLEU with tokenize=none, raw exact match, GER, ROUGE-L; confidence intervals grouped by four source videos are exploratory, not independent per-sentence proof. No production checkpoint, index, or renderer replacement; no training on ISLVT, and 200 human-review prompts remain untouched.
