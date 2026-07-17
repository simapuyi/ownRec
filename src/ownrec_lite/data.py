from __future__ import annotations

from collections import Counter
from typing import Iterable

import pandas as pd


def normalize_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(normalize_text(item) for item in value)
    if isinstance(value, dict):
        return " ".join(normalize_text(item) for item in value.values())
    return str(value).replace("\n", " ").strip()


def iterative_k_core(
    interactions: pd.DataFrame,
    user_col: str = "user_id",
    item_col: str = "item_id",
    k: int = 5,
) -> pd.DataFrame:
    """Repeatedly remove users and items with fewer than k interactions."""
    previous_size = -1
    current = interactions.copy()

    while previous_size != len(current):
        previous_size = len(current)
        valid_users = current[user_col].value_counts()
        current = current[current[user_col].isin(valid_users[valid_users >= k].index)]

        valid_items = current[item_col].value_counts()
        current = current[current[item_col].isin(valid_items[valid_items >= k].index)]

    return current.reset_index(drop=True)


def take_review_rows(review_stream: Iterable[dict], max_reviews: int) -> pd.DataFrame:
    rows = []
    for idx, row in enumerate(review_stream):
        if idx >= max_reviews:
            break
        user_id = row.get("user_id")
        item_id = row.get("parent_asin") or row.get("asin")
        timestamp = row.get("timestamp")
        if user_id and item_id and timestamp is not None:
            rows.append(
                {
                    "user_id": str(user_id),
                    "item_id": str(item_id),
                    "timestamp": int(timestamp),
                }
            )
    if not rows:
        raise ValueError("No usable review rows were collected.")
    frame = pd.DataFrame(rows)
    return frame.drop_duplicates(["user_id", "item_id", "timestamp"])


def cap_by_activity(
    interactions: pd.DataFrame,
    max_users: int,
    max_items: int,
) -> pd.DataFrame:
    users = interactions["user_id"].value_counts().head(max_users).index
    trimmed = interactions[interactions["user_id"].isin(users)].copy()
    items = trimmed["item_id"].value_counts().head(max_items).index
    trimmed = trimmed[trimmed["item_id"].isin(items)].copy()
    return trimmed.reset_index(drop=True)


def build_sequences(interactions: pd.DataFrame) -> dict[str, list[str]]:
    interactions = interactions.sort_values(["user_id", "timestamp"])
    sequences: dict[str, list[str]] = {}
    for user_id, group in interactions.groupby("user_id"):
        sequence = group.sort_values("timestamp")["item_id"].astype(str).tolist()
        deduped = []
        for item_id in sequence:
            if not deduped or deduped[-1] != item_id:
                deduped.append(item_id)
        if len(deduped) >= 3:
            sequences[str(user_id)] = deduped
    return sequences


def split_sequences(sequences: dict[str, list[str]]) -> dict[str, dict[str, list[str] | str]]:
    splits = {}
    for user_id, sequence in sequences.items():
        if len(sequence) < 3:
            continue
        splits[user_id] = {
            "train_history": sequence[:-2],
            "valid_history": sequence[:-2],
            "valid_target": sequence[-2],
            "test_history": sequence[:-1],
            "test_target": sequence[-1],
        }
    return splits


def collect_metadata(meta_stream: Iterable[dict], item_ids: set[str]) -> pd.DataFrame:
    remaining = set(item_ids)
    rows = []

    for row in meta_stream:
        item_id = row.get("parent_asin") or row.get("asin")
        if item_id not in remaining:
            continue

        title = normalize_text(row.get("title"))
        description = normalize_text(row.get("description"))
        features = normalize_text(row.get("features"))
        categories = normalize_text(row.get("categories"))
        details = normalize_text(row.get("details"))
        text = " ".join(
            part
            for part in [title, description, features, categories, details]
            if part
        )

        rows.append(
            {
                "item_id": str(item_id),
                "title": title,
                "description": description,
                "text": text[:4000],
            }
        )
        remaining.remove(item_id)
        if not remaining:
            break

    found = pd.DataFrame(rows)
    missing = item_ids - set(found["item_id"]) if len(found) else item_ids
    if missing:
        fallback = pd.DataFrame(
            [{"item_id": item_id, "title": item_id, "description": "", "text": item_id} for item_id in missing]
        )
        found = pd.concat([found, fallback], ignore_index=True)

    return found.drop_duplicates("item_id").reset_index(drop=True)


def summarize_interactions(interactions: pd.DataFrame) -> dict:
    return {
        "users": int(interactions["user_id"].nunique()),
        "items": int(interactions["item_id"].nunique()),
        "interactions": int(len(interactions)),
        "min_user_interactions": int(interactions["user_id"].value_counts().min()),
        "min_item_interactions": int(interactions["item_id"].value_counts().min()),
    }


def item_frequency(sequences: dict[str, list[str]]) -> Counter:
    counter: Counter = Counter()
    for sequence in sequences.values():
        counter.update(sequence)
    return counter
