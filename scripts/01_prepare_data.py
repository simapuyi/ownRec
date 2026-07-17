from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from datasets import load_dataset

from ownrec_lite.data import (
    build_sequences,
    cap_by_activity,
    collect_metadata,
    iterative_k_core,
    split_sequences,
    summarize_interactions,
    take_review_rows,
)
from ownrec_lite.utils import ensure_dir, set_seed, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a small Amazon Reviews subset.")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/data"))
    parser.add_argument("--category", default="Office_Products")
    parser.add_argument("--max_reviews", type=int, default=200000)
    parser.add_argument("--max_users", type=int, default=1000)
    parser.add_argument("--max_items", type=int, default=2000)
    parser.add_argument("--k_core", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.output_dir)

    review_config = f"raw_review_{args.category}"
    meta_config = f"raw_meta_{args.category}"

    print(f"Loading review stream: {review_config}")
    review_stream = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        review_config,
        split="full",
        streaming=True,
    )
    interactions = take_review_rows(review_stream, args.max_reviews)
    print("Raw subset:", summarize_interactions(interactions))

    interactions = iterative_k_core(interactions, k=args.k_core)
    interactions = cap_by_activity(interactions, args.max_users, args.max_items)
    interactions = iterative_k_core(interactions, k=args.k_core)
    interactions = interactions.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    print("Filtered subset:", summarize_interactions(interactions))

    sequences = build_sequences(interactions)
    splits = split_sequences(sequences)
    used_items = sorted({item for seq in sequences.values() for item in seq})

    print(f"Loading metadata stream: {meta_config}")
    meta_stream = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        meta_config,
        split="full",
        streaming=True,
    )
    items = collect_metadata(meta_stream, set(used_items))

    interactions.to_parquet(args.output_dir / "interactions.parquet", index=False)
    items.to_parquet(args.output_dir / "items.parquet", index=False)
    write_json(sequences, args.output_dir / "sequences.json")
    write_json(splits, args.output_dir / "splits.json")
    write_json(
        {
            "category": args.category,
            "summary": summarize_interactions(interactions),
            "sequence_users": len(sequences),
            "split_users": len(splits),
            "items_with_metadata": len(items),
        },
        args.output_dir / "summary.json",
    )
    print(f"Saved data to {args.output_dir}")


if __name__ == "__main__":
    main()
