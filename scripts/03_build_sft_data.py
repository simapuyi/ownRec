from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from ownrec_lite.keywords import build_token_documents, extract_tfidf_keywords
from ownrec_lite.sft_data import build_alignment_rows, build_rec_rows
from ownrec_lite.utils import ensure_dir, read_json, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build recommendation and SID alignment SFT files.")
    parser.add_argument("--items_file", type=Path, default=Path("outputs/sid/items_with_sid.parquet"))
    parser.add_argument("--splits_file", type=Path, default=Path("outputs/data/splits.json"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/sft_data"))
    parser.add_argument("--max_history", type=int, default=20)
    parser.add_argument("--top_keywords", type=int, default=8)
    parser.add_argument("--alignment_ratio", type=float, default=0.33)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    items = pd.read_parquet(args.items_file)
    splits = read_json(args.splits_file)

    token_documents = build_token_documents(items)
    sid_keywords = extract_tfidf_keywords(token_documents, top_m=args.top_keywords)
    write_json(sid_keywords, args.output_dir / "sid_keywords.json")

    train_rec = build_rec_rows(splits, items, "train", max_history=args.max_history)
    valid_rec = build_rec_rows(splits, items, "valid", max_history=args.max_history)
    test_rec = build_rec_rows(splits, items, "test", max_history=args.max_history)

    max_align = max(1, int(len(train_rec) * args.alignment_ratio))
    alignment = build_alignment_rows(sid_keywords, max_rows=max_align, seed=args.seed)
    train_full = train_rec + alignment

    write_jsonl(train_rec, args.output_dir / "train_rec_only.jsonl")
    write_jsonl(train_full, args.output_dir / "train_full.jsonl")
    write_jsonl(valid_rec, args.output_dir / "valid.jsonl")
    write_jsonl(test_rec, args.output_dir / "test.jsonl")
    write_json(
        {
            "train_rec_only": len(train_rec),
            "alignment": len(alignment),
            "train_full": len(train_full),
            "valid": len(valid_rec),
            "test": len(test_rec),
            "sid_tokens": sorted(sid_keywords),
        },
        args.output_dir / "sft_summary.json",
    )
    print(f"Saved SFT files to {args.output_dir}")


if __name__ == "__main__":
    main()
