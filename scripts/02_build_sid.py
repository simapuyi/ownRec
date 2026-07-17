from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from ownrec_lite.sid import add_sid_columns, collision_report, residual_kmeans, resolve_collisions
from ownrec_lite.utils import ensure_dir, set_seed, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build item semantic IDs with residual K-Means.")
    parser.add_argument("--items_file", type=Path, default=Path("outputs/data/items.parquet"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/sid"))
    parser.add_argument("--embedding_dir", type=Path, default=Path("outputs/embeddings"))
    parser.add_argument("--embedding_model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--clusters", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.output_dir)
    ensure_dir(args.embedding_dir)

    items = pd.read_parquet(args.items_file).reset_index(drop=True)
    texts = items["text"].fillna("").astype(str).tolist()

    encoder = SentenceTransformer(args.embedding_model, device=args.device)
    embeddings = encoder.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    np.save(args.embedding_dir / "item_embeddings.npy", embeddings)

    codes, codebooks, residual, residual_mse = residual_kmeans(
        embeddings,
        n_levels=args.levels,
        n_clusters=args.clusters,
        random_state=args.seed,
    )
    items = add_sid_columns(items, codes)
    before = collision_report(items)
    items = resolve_collisions(items, base_cluster_size=args.clusters)
    after = collision_report(items)

    items.to_parquet(args.output_dir / "items_with_sid.parquet", index=False)
    np.save(args.output_dir / "sid_codes.npy", codes)
    np.save(args.output_dir / "codebooks.npy", np.array(codebooks, dtype=object), allow_pickle=True)
    np.save(args.output_dir / "final_residual.npy", residual)
    write_json(
        {
            "levels": args.levels,
            "clusters": args.clusters,
            "residual_mse": residual_mse,
            "collision_before": before,
            "collision_after": after,
            "items": len(items),
        },
        args.output_dir / "sid_summary.json",
    )
    print(f"Saved SID files to {args.output_dir}")


if __name__ == "__main__":
    main()
