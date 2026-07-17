from __future__ import annotations

import math


def hit_rate(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    hits = sum(1 for rank in ranks if rank is not None and rank <= k)
    return hits / len(ranks)


def ndcg(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    score = 0.0
    for rank in ranks:
        if rank is not None and rank <= k:
            score += 1.0 / math.log2(rank + 1)
    return score / len(ranks)


def ranking_report(ranks: list[int | None], ks: tuple[int, ...] = (5, 10)) -> dict[str, float]:
    report = {}
    for k in ks:
        report[f"HR@{k}"] = hit_rate(ranks, k)
        report[f"NDCG@{k}"] = ndcg(ranks, k)
    return report
