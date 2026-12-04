"""
Flan-T5-small fine-tuning for context-augmented ISL gloss generation.

One checkpoint learns BOTH prompt forms, so RAG ON and RAG OFF run the same
model with the same decoding and differ only in whether the retrieved block is
present:

    Retrieved examples:
    English: are you free today
    ISL: YOU FREE TODAY
    Target English: are you free tomorrow
    Generate ISL gloss:

    Target English: are you free tomorrow
    Generate ISL gloss:

Rows come from the train split only (backend/data/splits.json). Paraphrases
are assigned to their closest source sentence; an ambiguous paraphrase is
dropped rather than allowed to leak across splits.

Colab:
  1. !pip install -q transformers datasets peft accelerate sentencepiece
  2. Mount/clone the repo so backend/data/splits.json and the corpus CSV are
     present, then run:
     python notebooks/finetune_t5_context.py --epochs 8 --batch-size 16
  3. Download backend/models/isl_gloss_t5.zip and extract it into
     backend/models/ (the archive contains an isl_gloss_t5/ folder, so this
     replaces backend/models/isl_gloss_t5/ and leaves the legacy model alone)

The run is only finished when TRAINING_INFO.txt contains prompt_format=context_v1;
without that line the backend deliberately keeps the legacy bare prompt.

The script writes prompt_format=context_v1 into TRAINING_INFO.txt, which is
what makes backend/gloss_generator.py switch to the structured prompt. Until
that marker exists the backend keeps using the legacy bare prompt.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_DIR / "backend"
SPLITS_FILE = BACKEND_DIR / "data" / "splits.json"
CORPUS_CSV = BACKEND_DIR / "ISL Corpus sign glosses.csv"
AUGMENTED_CSV = BACKEND_DIR / "augmented_glosses.csv"

MODEL_NAME = "google/flan-t5-small"
CONTEXT_FORMAT = "context_v1"
CONTEXT_EXAMPLES = 2


def norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def tokens(text: str) -> set[str]:
    return {w.strip(".,!?;:'\"") for w in norm(text).split() if w.strip(".,!?;:'\"")}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def load_splits() -> dict:
    if not SPLITS_FILE.exists():
        raise SystemExit(f"Missing {SPLITS_FILE}; run backend/build_splits.py first")
    return json.loads(SPLITS_FILE.read_text(encoding="utf-8"))


def corpus_pairs() -> list[tuple[str, str]]:
    pairs = []
    with open(CORPUS_CSV, encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            sentence = (row.get("Sentence") or "").strip()
            gloss = " ".join((row.get("SIGN GLOSSES") or "").split())
            if sentence and gloss:
                pairs.append((sentence, gloss))
    return pairs


def assign_source(sentence: str, sources: list[tuple[str, str]]) -> int | None:
    """Index of the closest source sentence, or None when ambiguous."""
    target = tokens(sentence)
    scored = sorted(
        ((jaccard(target, tokens(src)), i) for i, (src, _) in enumerate(sources)),
        reverse=True,
    )
    if not scored or scored[0][0] < 0.5:
        return None
    if len(scored) > 1 and scored[0][0] - scored[1][0] < 0.15:
        return None  # ambiguous: dropping is safer than leaking
    return scored[0][1]


def context_prompt(query: str, examples: list[tuple[str, str]]) -> str:
    lines = ["Retrieved examples:"]
    for sentence, gloss in examples:
        lines.append(f"English: {sentence}")
        lines.append(f"ISL: {gloss}")
    lines.append(f"Target English: {query}")
    lines.append("Generate ISL gloss:")
    return "\n".join(lines)


def bare_prompt(query: str) -> str:
    return f"Target English: {query}\nGenerate ISL gloss:"


def build_rows() -> tuple[list[dict], dict]:
    splits = load_splits()
    entries = splits["sentences"]
    sources = corpus_pairs()

    train_indices = [
        i for i, (sentence, _) in enumerate(sources)
        if (entries.get(norm(sentence)) or {}).get("split") == "train"
    ]
    if not train_indices:
        raise SystemExit("No train-split corpus sentences found")
    train_set = set(train_indices)

    # Paraphrases, assigned to a train source and dropped when ambiguous.
    paraphrase_rows: list[tuple[int, str, str]] = []
    if AUGMENTED_CSV.exists():
        with open(AUGMENTED_CSV, encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                inp = (row.get("input") or "").strip()
                out = " ".join((row.get("output") or "").split())
                if not inp or not out:
                    continue
                src = assign_source(inp, sources)
                if src is not None and src in train_set:
                    paraphrase_rows.append((src, inp, out))

    rng = random.Random(42)
    rows: list[dict] = []
    for src in train_indices:
        sentence, gloss = sources[src]
        family = [(inp, out) for s, inp, out in paraphrase_rows if s == src]
        family.insert(0, (sentence, gloss))

        for inp, out in family:
            rows.append({"input_text": bare_prompt(inp), "target_text": out})

            others = [i for i in train_indices if i != src]
            picks = rng.sample(others, min(CONTEXT_EXAMPLES, len(others)))
            examples = [sources[i] for i in picks]
            rows.append({
                "input_text": context_prompt(inp, examples),
                "target_text": out,
            })

    rng.shuffle(rows)
    stats = {
        "rows": len(rows),
        "train_sources": len(train_indices),
        "paraphrases_kept": len(paraphrase_rows),
        "context_rows": sum(1 for r in rows if r["input_text"].startswith("Retrieved examples:")),
    }
    return rows, stats


def save_artifacts(model, tokenizer, out_dir: Path, stats: dict, args, train_loss, eval_loss) -> None:
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    (out_dir / "TRAINING_INFO.txt").write_text(
        f"base={MODEL_NAME}\nepochs={args.epochs}\nbatch={args.batch_size}\n"
        f"lr={args.lr}\nlora_r={args.lora_r}\nrows={stats['rows']}\n"
        f"train_loss={train_loss}\neval_loss={eval_loss}\n"
        f"prompt_format={CONTEXT_FORMAT}\n",
        encoding="utf-8",
    )
    zip_path = out_dir.parent / f"{out_dir.name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in out_dir.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(out_dir.parent))
    print(f"saved -> {out_dir}")
    print(f"zip -> {zip_path}")


def train_simple(model, tokenizer, rows, val_rows, args, out_dir: Path, stats: dict) -> int:
    """Dependency-free training loop (no datasets/accelerate/Trainer).

    HuggingFace `datasets` needs pyarrow, which some locked-down Windows
    machines block at the DLL level. This loop uses plain tensors, so it runs
    there and on Colab alike.
    """
    import math

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    def encode(source_rows):
        enc = tokenizer(
            [r["input_text"] for r in source_rows],
            max_length=args.max_input,
            truncation=True,
            padding=False,
        )
        dec = tokenizer(
            [r["target_text"] for r in source_rows],
            max_length=args.max_target,
            truncation=True,
            padding=False,
        )
        return [
            (i, a, t)
            for i, a, t in zip(enc["input_ids"], enc["attention_mask"], dec["input_ids"])
        ]

    def collate(batch):
        max_i = max(len(b[0]) for b in batch)
        max_t = max(len(b[2]) for b in batch)
        pad = tokenizer.pad_token_id
        input_ids, attention, labels = [], [], []
        for i, a, t in batch:
            input_ids.append(i + [pad] * (max_i - len(i)))
            attention.append(a + [0] * (max_i - len(a)))
            labels.append(t + [-100] * (max_t - len(t)))
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
            "attention_mask": torch.tensor(attention, dtype=torch.long, device=device),
            "labels": torch.tensor(labels, dtype=torch.long, device=device),
        }

    train_encoded = encode(rows)
    val_encoded = encode(val_rows) if val_rows else []
    train_loader = torch.utils.data.DataLoader(
        train_encoded, batch_size=args.batch_size, shuffle=True, collate_fn=collate
    )
    val_loader = torch.utils.data.DataLoader(
        val_encoded, batch_size=args.batch_size, shuffle=False, collate_fn=collate
    ) if val_encoded else None

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    steps_per_epoch = max(1, math.ceil(len(train_encoded) / args.batch_size))
    total_steps = steps_per_epoch * int(math.ceil(args.epochs))
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup = min(2 if args.max_steps > 0 else 20, max(1, total_steps // 10))

    def lr_lambda(step):
        return min(1.0, (step + 1) / warmup)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def evaluate() -> float | None:
        if val_loader is None:
            return None
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                total += float(model(**batch).loss)
                count += 1
        model.train()
        return total / count if count else None

    step = 0
    running, seen = 0.0, 0
    for epoch in range(int(math.ceil(args.epochs))):
        for batch in train_loader:
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            running += float(loss.detach())
            seen += 1
            step += 1
            if step % (1 if args.max_steps > 0 else 10) == 0:
                print(
                    f"step {step}/{total_steps} epoch {epoch + 1} "
                    f"loss {running / seen:.4f} lr {scheduler.get_last_lr()[0]:.2e}"
                )

            if args.max_steps > 0 and step >= args.max_steps:
                break

        eval_loss = evaluate()
        print(f"epoch {epoch + 1} done: train_loss {running / max(1, seen):.4f} "
              f"eval_loss {eval_loss if eval_loss is not None else 'n/a'}")
        if args.max_steps > 0 and step >= args.max_steps:
            break

    eval_loss = evaluate()
    save_artifacts(
        model, tokenizer, out_dir, stats, args,
        train_loss=round(running / max(1, seen), 6),
        eval_loss=round(eval_loss, 6) if eval_loss is not None else "n/a",
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=float, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--max-input", type=int, default=512)
    parser.add_argument("--max-target", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=BACKEND_DIR / "models" / "isl_gloss_t5")
    parser.add_argument("--no-lora", action="store_true")
    # Plain tensor loop: works where pyarrow/datasets is blocked.
    parser.add_argument("--simple", action="store_true")
    # >0 runs a bounded smoke pass (no epoch eval/save) to measure CPU speed.
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    rows, stats = build_rows()
    print(f"rows={stats['rows']} {stats}")
    if len(rows) < 20:
        raise SystemExit("Too few training rows; check the split manifest and CSV")

    # Validation: held-out rows from the val split sources only.
    splits = load_splits()
    entries = splits["sentences"]
    sources = corpus_pairs()
    val_rows: list[dict] = []
    for sentence, gloss in sources:
        if (entries.get(norm(sentence)) or {}).get("split") != "val":
            continue
        val_rows.append({"input_text": bare_prompt(sentence), "target_text": gloss})
        others = [s for s, _ in sources if (entries.get(norm(s)) or {}).get("split") == "train"]
        if others:
            rng = random.Random(7)
            picks = rng.sample(others, min(CONTEXT_EXAMPLES, len(others)))
            examples = [
                (s, g) for s, g in sources if s in picks
            ]
            val_rows.append({
                "input_text": context_prompt(sentence, examples),
                "target_text": gloss,
            })

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    if not args.no_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                inference_mode=False,
                r=args.lora_r,
                lora_alpha=32,
                lora_dropout=0.1,
                target_modules=["q", "v"],
                bias="none",
            ),
        )
        model.print_trainable_parameters()

    out_dir: Path = args.out
    if args.simple:
        return train_simple(model, tokenizer, rows, val_rows, args, out_dir, stats)

    from datasets import Dataset
    from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments

    def tokenize(batch):
        inputs = tokenizer(
            batch["input_text"],
            max_length=args.max_input,
            truncation=True,
            padding="max_length",
        )
        targets = tokenizer(
            batch["target_text"],
            max_length=args.max_target,
            truncation=True,
            padding="max_length",
        )
        labels = targets["input_ids"]
        inputs["labels"] = [
            [(t if t != tokenizer.pad_token_id else -100) for t in seq]
            for seq in labels
        ]
        return inputs

    train_ds = Dataset.from_list(rows).map(tokenize, batched=True, remove_columns=["input_text", "target_text"])
    val_ds = Dataset.from_list(val_rows or rows[:10]).map(tokenize, batched=True, remove_columns=["input_text", "target_text"])

    out_dir: Path = args.out
    use_cuda = torch.cuda.is_available()
    smoke = args.max_steps > 0
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir.parent / "isl_gloss_t5_context_checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=2 if smoke else 20,
        logging_steps=1 if smoke else 10,
        eval_strategy="no" if smoke else "epoch",
        save_strategy="no" if smoke else "epoch",
        load_best_model_at_end=not smoke,
        metric_for_best_model=None if smoke else "eval_loss",
        predict_with_generate=False,
        fp16=use_cuda,
        bf16=False,
        report_to="none",
        save_total_limit=2,
        seed=args.seed,
        dataloader_num_workers=0,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, label_pad_token_id=-100),
        processing_class=tokenizer,
    )
    result = trainer.train()
    eval_result = trainer.evaluate()
    print(f"train_loss={result.training_loss:.4f} eval_loss={eval_result.get('eval_loss'):.4f}")

    save_artifacts(
        model, tokenizer, out_dir, stats, args,
        train_loss=result.training_loss,
        eval_loss=eval_result.get("eval_loss"),
    )

    ckpt_root = out_dir.parent / "isl_gloss_t5_context_checkpoints"
    if ckpt_root.exists():
        shutil.rmtree(ckpt_root, ignore_errors=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
