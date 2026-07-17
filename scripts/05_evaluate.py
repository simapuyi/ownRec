from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import torch
from peft import PeftModel
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from ownrec_lite.metrics import ranking_report
from ownrec_lite.utils import ensure_dir, read_jsonl, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate by scoring valid item SID candidates.")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--adapter_dir", type=Path, required=True)
    parser.add_argument("--items_file", type=Path, default=Path("outputs/sid/items_with_sid.parquet"))
    parser.add_argument("--test_file", type=Path, default=Path("outputs/sft_data/test.jsonl"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/results"))
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--candidate_limit", type=int, default=0, help="0 means score all items.")
    parser.add_argument("--max_examples", type=int, default=0, help="0 means evaluate all test rows.")
    return parser.parse_args()


def encode_candidate(tokenizer, prompt: str, target: str) -> dict:
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    return {
        "input_ids": prompt_ids + target_ids,
        "labels": [-100] * len(prompt_ids) + target_ids,
    }


def collate(tokenizer, rows: list[dict]) -> dict[str, torch.Tensor]:
    max_len = max(len(row["input_ids"]) for row in rows)
    input_ids, attention_mask, labels = [], [], []
    for row in rows:
        pad_len = max_len - len(row["input_ids"])
        input_ids.append(row["input_ids"] + [tokenizer.pad_token_id] * pad_len)
        attention_mask.append([1] * len(row["input_ids"]) + [0] * pad_len)
        labels.append(row["labels"] + [-100] * pad_len)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


@torch.no_grad()
def score_targets(model, tokenizer, prompt: str, targets: list[str], batch_size: int) -> list[float]:
    scores = []
    for start in range(0, len(targets), batch_size):
        batch_targets = targets[start : start + batch_size]
        rows = [encode_candidate(tokenizer, prompt, target) for target in batch_targets]
        batch = collate(tokenizer, rows)
        batch = {key: value.to(model.device) for key, value in batch.items()}
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        ).logits
        log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
        shifted_labels = batch["labels"][:, 1:]
        mask = shifted_labels.ne(-100)
        safe_labels = shifted_labels.masked_fill(~mask, 0)
        token_scores = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        sequence_scores = (token_scores * mask).sum(dim=1)
        scores.extend(sequence_scores.detach().cpu().float().tolist())
    return scores


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=quant_config,
        device_map="auto",
    )
    base_model.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    model.eval()

    items = pd.read_parquet(args.items_file)
    candidates = items["sid"].astype(str).tolist()
    if args.candidate_limit and args.candidate_limit > 0:
        candidates = candidates[: args.candidate_limit]

    test_rows = list(read_jsonl(args.test_file))
    if args.max_examples and args.max_examples > 0:
        test_rows = test_rows[: args.max_examples]

    ranks = []
    examples = []
    for row in tqdm(test_rows, desc="Evaluating"):
        target = row["target"]
        local_candidates = candidates
        if target not in local_candidates:
            local_candidates = candidates + [target]

        scores = score_targets(model, tokenizer, row["prompt"], local_candidates, args.batch_size)
        ranked_indices = sorted(range(len(local_candidates)), key=lambda idx: scores[idx], reverse=True)
        ranked = [local_candidates[idx] for idx in ranked_indices]
        rank = ranked.index(target) + 1 if target in ranked else None
        ranks.append(rank)
        if len(examples) < 5:
            examples.append(
                {
                    "target": target,
                    "rank": rank,
                    "top10": ranked[:10],
                }
            )

    report = ranking_report(ranks, ks=(5, 10))
    report["examples"] = examples
    report["evaluated_users"] = len(test_rows)
    report["candidate_count"] = len(candidates)
    write_json(report, args.output_dir / f"{args.adapter_dir.name}_metrics.json")
    print(report)


if __name__ == "__main__":
    main()
