from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

from ownrec_lite.utils import read_json, read_jsonl, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a QLoRA generative recommender.")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--items_file", type=Path, default=Path("outputs/sid/items_with_sid.parquet"))
    parser.add_argument("--train_file", type=Path, default=Path("outputs/sft_data/train_rec_only.jsonl"))
    parser.add_argument("--valid_file", type=Path, default=Path("outputs/sft_data/valid.jsonl"))
    parser.add_argument("--sid_keywords_file", type=Path, default=Path("outputs/sft_data/sid_keywords.json"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/checkpoints/random_init"))
    parser.add_argument("--semantic_init", action="store_true")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def tokenize_rows(rows: list[dict], tokenizer, max_length: int) -> list[dict]:
    tokenized = []
    for row in rows:
        prompt_ids = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
        target_ids = tokenizer(row["target"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
        input_ids = (prompt_ids + target_ids)[:max_length]
        labels = ([-100] * len(prompt_ids) + target_ids)[:max_length]
        attention_mask = [1] * len(input_ids)
        tokenized.append(
            {
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": attention_mask,
            }
        )
    return tokenized


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return self.rows[idx]


class CausalCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}

        for item in features:
            pad_len = max_len - len(item["input_ids"])
            batch["input_ids"].append(item["input_ids"] + [self.tokenizer.pad_token_id] * pad_len)
            batch["attention_mask"].append(item["attention_mask"] + [0] * pad_len)
            batch["labels"].append(item["labels"] + [-100] * pad_len)

        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def collect_sid_tokens(items_file: Path) -> list[str]:
    items = pd.read_parquet(items_file)
    return sorted({token for tokens in items["sid_tokens"] for token in tokens})


def apply_semantic_init(model, tokenizer, sid_keywords: dict[str, list[str]]) -> None:
    embeddings = model.get_input_embeddings().weight
    sid_ids = {tokenizer.convert_tokens_to_ids(token) for token in sid_keywords}

    with torch.no_grad():
        for sid_token, keywords in sid_keywords.items():
            if not keywords:
                continue
            sid_id = tokenizer.convert_tokens_to_ids(sid_token)
            keyword_ids = tokenizer(" ".join(keywords), add_special_tokens=False)["input_ids"]
            keyword_ids = [idx for idx in keyword_ids if idx not in sid_ids and idx != tokenizer.unk_token_id]
            if not keyword_ids:
                continue
            keyword_tensor = torch.tensor(keyword_ids, device=embeddings.device)
            semantic_vector = embeddings[keyword_tensor].float().mean(dim=0)
            embeddings[sid_id].copy_(semantic_vector.to(embeddings.dtype))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    sid_tokens = collect_sid_tokens(args.items_file)
    tokenizer.add_tokens(sid_tokens, special_tokens=True)

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=quant_config,
        device_map="auto",
    )
    model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False

    if args.semantic_init:
        sid_keywords = read_json(args.sid_keywords_file)
        apply_semantic_init(model, tokenizer, sid_keywords)
        print("Applied TF-IDF semantic initialization to SID embeddings.")

    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        modules_to_save=["embed_tokens", "lm_head"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_rows = tokenize_rows(list(read_jsonl(args.train_file)), tokenizer, args.max_length)
    valid_rows = tokenize_rows(list(read_jsonl(args.valid_file)), tokenizer, args.max_length)
    train_dataset = ListDataset(train_rows)
    valid_dataset = ListDataset(valid_rows)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        fp16=True,
        logging_steps=20,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        evaluation_strategy="steps",
        save_strategy="steps",
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=CausalCollator(tokenizer),
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved adapter and tokenizer to {args.output_dir}")


if __name__ == "__main__":
    main()
