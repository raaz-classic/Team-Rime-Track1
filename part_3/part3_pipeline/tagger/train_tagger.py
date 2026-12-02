"""Fine-tune the word tagger: the team's learned Part 3 contribution (run on Colab).

Starting model: PhysicsWallahAI/muril-hinglish-lid at a pinned commit (the same
checkpoint the ablation system E1 uses unchanged). Its HINDI / ENGLISH output rows
are copied into a new 3-way head (ENGLISH, HINDI, NAME); the NAME row starts as the
mean of the old rows. Each word is labelled on its first sub-token; other
sub-tokens and non-Latin words ('O') are ignored by the loss. Homograph target
words get a higher loss weight because they are the hard, rare cases.

    python train_tagger.py --data data --out tagger_model
"""
import argparse
import hashlib
import json
import os
import platform
import random
import time

import numpy as np
import torch
from torch import nn
from transformers import (AutoModelForTokenClassification, AutoTokenizer, Trainer,
                          TrainingArguments, set_seed)

BASE = "PhysicsWallahAI/muril-hinglish-lid"
BASE_REVISION = "78c7329b9e6b713a6399d05e9cf13d7cff9c7a82"
LABELS = ["ENGLISH", "HINDI", "NAME"]
L2I = {"EN": 0, "HI": 1, "NAME": 2}


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def old_label_kind(name):
    n = str(name).upper().replace("B-", "").replace("I-", "")
    if "HIN" in n or n in {"HI"}:
        return "HINDI"
    if "ENG" in n or n in {"EN"}:
        return "ENGLISH"
    return None


def build_model(base, revision):
    model = AutoModelForTokenClassification.from_pretrained(base, revision=revision)
    old = model.classifier
    old_names = model.config.id2label
    rows = {}
    for i, name in old_names.items():
        kind = old_label_kind(name)
        if kind and kind not in rows:
            rows[kind] = int(i)
    print("base labels:", old_names, "-> reused rows:", rows)
    new = nn.Linear(old.in_features, len(LABELS))
    with torch.no_grad():
        new.weight.copy_(old.weight.mean(0, keepdim=True).repeat(len(LABELS), 1))
        new.bias.copy_(old.bias.mean().repeat(len(LABELS)))
        for j, lab in enumerate(LABELS):
            if lab in rows:
                new.weight[j] = old.weight[rows[lab]]
                new.bias[j] = old.bias[rows[lab]]
    model.classifier = new
    model.num_labels = len(LABELS)
    model.config.num_labels = len(LABELS)
    model.config.id2label = {i: l for i, l in enumerate(LABELS)}
    model.config.label2id = {l: i for i, l in enumerate(LABELS)}
    return model


def load_rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def encode(rows, tok, max_length, target_weight, name_weight):
    feats = []
    for r in rows:
        enc = tok(r["words"], is_split_into_words=True, truncation=True, max_length=max_length)
        labels, weights, seen = [], [], set()
        for wid in enc.word_ids():
            if wid is None or wid in seen or r["labels"][wid] not in L2I:
                labels.append(-100)
                weights.append(0.0)
            else:
                seen.add(wid)
                lab = r["labels"][wid]
                labels.append(L2I[lab])
                w = target_weight if wid == r.get("target_index") else \
                    name_weight if lab == "NAME" else 1.0
                weights.append(w)
        feats.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                      "labels": labels, "loss_weights": weights})
    return feats


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)

        def pad(key, value, dtype):
            return torch.tensor([b[key] + [value] * (n - len(b[key])) for b in batch], dtype=dtype)

        return {"input_ids": pad("input_ids", self.pad_id, torch.long),
                "attention_mask": pad("attention_mask", 0, torch.long),
                "labels": pad("labels", -100, torch.long),
                "loss_weights": pad("loss_weights", 0.0, torch.float)}


class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        weights = inputs.pop("loss_weights")
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        per_tok = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1),
                                              ignore_index=-100, reduction="none")
        w = weights.view(-1)
        loss = (per_tok * w).sum() / w.sum().clamp(min=1e-6)
        return (loss, outputs) if return_outputs else loss


def token_accuracy(eval_pred):
    logits, labels = eval_pred
    pred = logits.argmax(-1)
    mask = labels != -100
    return {"word_accuracy": float((pred[mask] == labels[mask]).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="tagger_model")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--base-revision", default=BASE_REVISION)
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--target-weight", type=float, default=3.0)
    ap.add_argument("--name-weight", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.base, revision=args.base_revision)
    model = build_model(args.base, args.base_revision)
    n_params = sum(p.numel() for p in model.parameters())

    files = {s: os.path.join(args.data, f"{s}.jsonl") for s in ("train", "validation")}
    train = encode(load_rows(files["train"]), tok, args.max_length, args.target_weight, args.name_weight)
    val = encode(load_rows(files["validation"]), tok, args.max_length, args.target_weight, args.name_weight)
    print(f"train {len(train)}  validation {len(val)}  parameters {n_params / 1e6:.1f}M")

    targs = TrainingArguments(
        output_dir=os.path.join(args.out, "checkpoints"), num_train_epochs=args.epochs,
        learning_rate=args.lr, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64, warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay, lr_scheduler_type="linear",
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=25, fp16=torch.cuda.is_available(), seed=args.seed, data_seed=args.seed,
        report_to="none", remove_unused_columns=False)
    trainer = WeightedTrainer(model=model, args=targs, train_dataset=train, eval_dataset=val,
                              data_collator=Collator(tok.pad_token_id),
                              compute_metrics=token_accuracy)
    trainer.train()
    final = trainer.evaluate()

    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    weights_file = os.path.join(args.out, "model.safetensors")
    meta = {
        "base_model": args.base, "base_revision": args.base_revision, "labels": LABELS,
        "parameters": n_params, "hyperparameters": vars(args),
        "train_rows": len(train), "validation_rows": len(val),
        "data_sha256": {s: file_sha(p) for s, p in files.items()},
        "splits": json.load(open(os.path.join(args.data, "splits.json"))),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "final_validation": final, "log_history": trainer.state.log_history,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_seconds": round(time.time() - t0, 1),
        "torch": torch.__version__, "python": platform.python_version(),
        "model_sha256": file_sha(weights_file) if os.path.exists(weights_file) else None,
    }
    import transformers
    meta["transformers"] = transformers.__version__
    with open(os.path.join(args.out, "training_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    print(json.dumps({k: meta[k] for k in ("final_validation", "train_seconds", "model_sha256")},
                     indent=2, default=str))


if __name__ == "__main__":
    main()
