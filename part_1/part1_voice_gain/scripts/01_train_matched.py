#!/usr/bin/env python3
"""Reproducible matched LoRA fine-tuning entrypoint for Part 1 Voice Gain.

Mirrors the LoRA training setup used for Svara-TTS v1 (r=64, alpha=64,
bf16, gradient checkpointing) with fixed seeds so that Final System and
Voice-Gain Baseline differ only in their training manifest/dataset.
"""

from __future__ import annotations

import argparse
import gc
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import load_from_disk
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

PAD_TOKEN_ID = 128263


class TTSDataCollator:
    """Pad variable-length SNAC+text token sequences for causal LM training."""

    def __init__(self, pad_token_id: int = PAD_TOKEN_ID) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids, labels, masks = [], [], []
        for item in batch:
            pad = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [self.pad_token_id] * pad)
            labels.append(item["labels"] + [-100] * pad)
            masks.append(item["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


class MemoryCleaner(TrainerCallback):
    """Periodically release unused CUDA cache during training."""

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 20 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def fix_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def load_base_model(model_name: str, revision: str | None, load_in_4bit: bool, bf16: bool):
    kwargs: dict = {"device_map": "auto"}
    if revision:
        kwargs["revision"] = revision
    if load_in_4bit:
        kwargs.update({"load_in_4bit": True, "torch_dtype": torch.float16})
    else:
        kwargs["torch_dtype"] = torch.bfloat16 if bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    tokenizer.pad_token_id = PAD_TOKEN_ID
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    return model, tokenizer


def attach_lora(model, lora_cfg: dict, resume_adapter: str | None = None):
    if resume_adapter:
        return PeftModel.from_pretrained(model, resume_adapter, is_trainable=True)
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_cfg["rank"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg.get("dropout", 0.05),
        bias=lora_cfg.get("bias", "none"),
        target_modules=lora_cfg["target_modules"],
    )
    return get_peft_model(model, config)


def main() -> int:
    parser = argparse.ArgumentParser(description="Matched LoRA training for Part 1 Voice Gain.")
    parser.add_argument("--config", type=Path, required=True, help="Path to final_system.yaml or voice_gain_baseline.yaml")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Override tokenized HuggingFace dataset directory")
    parser.add_argument("--resume-adapter", type=str, default=None, help="Optional existing LoRA adapter to continue from")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved training configuration and exit")
    args = parser.parse_args()

    part1_root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train_cfg = cfg["training"]
    lora_cfg = cfg["lora"]
    model_cfg = cfg["model"]

    dataset_dir = args.dataset_dir or (part1_root / cfg["training_data"]["dataset_dir"])
    output_dir = part1_root / train_cfg["output_dir"]
    merged_dir = part1_root / train_cfg["merged_dir"]

    print("=" * 60)
    print(f"Team {cfg['team_id']} | Role: {cfg['role']} | Language: {cfg['language']}")
    print(f"Base model   : {model_cfg['base_model']}@{model_cfg.get('base_revision', 'HEAD')}")
    print(f"Dataset dir  : {dataset_dir}")
    print(f"Output dir   : {output_dir}")
    print(f"Merged dir   : {merged_dir}")
    print(f"Seed         : {train_cfg['seed']} | LoRA r={lora_cfg['rank']} | LR={train_cfg['learning_rate']}")
    print("=" * 60)

    if args.dry_run:
        return 0

    if not dataset_dir.exists():
        raise SystemExit(f"Tokenized dataset directory not found: {dataset_dir}")

    fix_all_seeds(int(train_cfg["seed"]))
    model, tokenizer = load_base_model(
        model_cfg["base_model"],
        model_cfg.get("base_revision"),
        bool(train_cfg.get("load_in_4bit", False)),
        bool(train_cfg.get("bf16", True)),
    )
    model = attach_lora(model, lora_cfg, resume_adapter=args.resume_adapter)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    dataset = load_from_disk(str(dataset_dir))
    train_ds = dataset["train"]
    val_ds = dataset["validation"] if "validation" in dataset else None

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=train_cfg["epochs"],
        per_device_train_batch_size=train_cfg["batch_size"],
        gradient_accumulation_steps=train_cfg["grad_accum"],
        learning_rate=float(train_cfg["learning_rate"]),
        bf16=bool(train_cfg.get("bf16", True)),
        fp16=bool(train_cfg.get("fp16", False)),
        eval_strategy="steps" if val_ds is not None else "no",
        eval_steps=train_cfg["eval_steps"],
        save_strategy="steps",
        save_steps=train_cfg["save_steps"],
        logging_steps=10,
        seed=int(train_cfg["seed"]),
        data_seed=int(train_cfg["seed"]),
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=TTSDataCollator(),
        callbacks=[MemoryCleaner()],
    )
    trainer.train()

    adapter_dir = output_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    merged_model = model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))
    print(f"Saved merged checkpoint to {merged_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
