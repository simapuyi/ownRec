from __future__ import annotations

import random

import pandas as pd


def sid_text(tokens: list[str]) -> str:
    return "".join(tokens)


def format_history(item_ids: list[str], item_to_sid_tokens: dict[str, list[str]], max_history: int) -> str:
    clipped = item_ids[-max_history:]
    return "\n".join(sid_text(item_to_sid_tokens[item_id]) for item_id in clipped if item_id in item_to_sid_tokens)


def recommendation_prompt(history: str) -> str:
    return (
        "User purchase history is represented by item semantic IDs:\n"
        f"{history}\n\n"
        "Predict the next item semantic ID.\n"
        "Answer:"
    )


def semantic_to_sid_prompt(keywords: list[str]) -> str:
    joined = ", ".join(keywords)
    return (
        "Identify the semantic ID token associated with these common item features:\n"
        f"{joined}\n\n"
        "Answer:"
    )


def sid_to_semantic_prompt(sid_token: str) -> str:
    return (
        f"Describe the common item features represented by {sid_token}.\n\n"
        "Answer:"
    )


def build_rec_rows(
    splits: dict,
    items: pd.DataFrame,
    split_name: str,
    max_history: int = 20,
) -> list[dict]:
    item_to_sid = dict(zip(items["item_id"].astype(str), items["sid_tokens"]))
    rows = []

    for user_id, data in splits.items():
        if split_name == "train":
            train_sequence = data["train_history"]
            for target_idx in range(1, len(train_sequence)):
                history = train_sequence[:target_idx]
                target = train_sequence[target_idx]
                if target not in item_to_sid:
                    continue
                history_text = format_history(history, item_to_sid, max_history)
                if not history_text:
                    continue
                rows.append(
                    {
                        "task": "recommendation",
                        "user_id": user_id,
                        "target_item_id": target,
                        "prompt": recommendation_prompt(history_text),
                        "target": sid_text(item_to_sid[target]),
                    }
                )
            continue
        elif split_name == "valid":
            history = data["valid_history"]
            target = data["valid_target"]
        elif split_name == "test":
            history = data["test_history"]
            target = data["test_target"]
        else:
            raise ValueError(f"Unknown split: {split_name}")

        if not history or target not in item_to_sid:
            continue
        history_text = format_history(history, item_to_sid, max_history)
        if not history_text:
            continue
        rows.append(
            {
                "task": "recommendation",
                "user_id": user_id,
                "target_item_id": target,
                "prompt": recommendation_prompt(history_text),
                "target": sid_text(item_to_sid[target]),
            }
        )

    return rows


def build_alignment_rows(
    sid_keywords: dict[str, list[str]],
    max_rows: int | None = None,
    seed: int = 42,
) -> list[dict]:
    rows = []
    for sid_token, keywords in sid_keywords.items():
        if not keywords:
            continue
        semantic = ", ".join(keywords)
        rows.append(
            {
                "task": "semantic_to_sid",
                "prompt": semantic_to_sid_prompt(keywords),
                "target": sid_token,
            }
        )
        rows.append(
            {
                "task": "sid_to_semantic",
                "prompt": sid_to_semantic_prompt(sid_token),
                "target": semantic,
            }
        )

    random.Random(seed).shuffle(rows)
    if max_rows is not None:
        return rows[:max_rows]
    return rows
