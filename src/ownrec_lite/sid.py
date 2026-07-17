from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans


LEVEL_PREFIXES = ("a", "b", "c", "d", "e")


def residual_kmeans(
    vectors: np.ndarray,
    n_levels: int = 3,
    n_clusters: int = 64,
    random_state: int = 42,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, list[float]]:
    if vectors.ndim != 2:
        raise ValueError("vectors must be a 2D matrix.")
    if n_levels > len(LEVEL_PREFIXES):
        raise ValueError(f"n_levels must be <= {len(LEVEL_PREFIXES)}.")

    residual = vectors.astype(np.float32).copy()
    codes = []
    codebooks = []
    residual_mse = []

    for level in range(n_levels):
        kmeans = MiniBatchKMeans(
            n_clusters=n_clusters,
            batch_size=min(2048, len(residual)),
            n_init="auto",
            random_state=random_state + level,
        )
        labels = kmeans.fit_predict(residual)
        centers = kmeans.cluster_centers_.astype(np.float32)
        residual = residual - centers[labels]

        codes.append(labels.astype(np.int32))
        codebooks.append(centers)
        residual_mse.append(float(np.mean(residual**2)))

    return np.stack(codes, axis=1), codebooks, residual, residual_mse


def code_to_tokens(code: np.ndarray | list[int]) -> list[str]:
    return [f"<{LEVEL_PREFIXES[level]}_{int(value)}>" for level, value in enumerate(code)]


def add_sid_columns(items: pd.DataFrame, codes: np.ndarray) -> pd.DataFrame:
    if len(items) != len(codes):
        raise ValueError("items and codes must have the same length.")

    result = items.copy()
    result["sid_tokens"] = [code_to_tokens(code) for code in codes]
    result["sid"] = result["sid_tokens"].map("".join)
    return result


def resolve_collisions(items: pd.DataFrame, base_cluster_size: int) -> pd.DataFrame:
    """Give duplicate full SIDs unique extra last-level tokens."""
    result = items.copy()
    next_extra_code = base_cluster_size

    for _, group in result.groupby("sid", sort=False):
        if len(group) <= 1:
            continue
        for row_idx in group.index[1:]:
            tokens = list(result.at[row_idx, "sid_tokens"])
            last_prefix = tokens[-1].split("_", 1)[0].lstrip("<")
            tokens[-1] = f"<{last_prefix}_{next_extra_code}>"
            next_extra_code += 1
            result.at[row_idx, "sid_tokens"] = tokens
            result.at[row_idx, "sid"] = "".join(tokens)

    if not result["sid"].is_unique:
        raise RuntimeError("SID collision resolution failed.")
    return result


def collision_report(items: pd.DataFrame) -> dict:
    counts = items["sid"].value_counts()
    duplicated = counts[counts > 1]
    duplicated_items = int(duplicated.sum())
    return {
        "collision_sids": int(len(duplicated)),
        "collision_items": duplicated_items,
        "collision_rate": float(duplicated_items / max(len(items), 1)),
    }
