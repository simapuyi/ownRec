from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def build_token_documents(items: pd.DataFrame) -> dict[str, str]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for row in items.itertuples(index=False):
        text = getattr(row, "text", "") or ""
        for sid_token in getattr(row, "sid_tokens"):
            grouped[sid_token].append(text)
    return {token: " ".join(texts) for token, texts in grouped.items()}


def extract_tfidf_keywords(
    token_documents: dict[str, str],
    top_m: int = 8,
    max_features: int = 10000,
    min_df: int = 1,
) -> dict[str, list[str]]:
    tokens = list(token_documents)
    documents = [token_documents[token] for token in tokens]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=min_df,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b",
    )
    matrix = vectorizer.fit_transform(documents)
    terms = np.asarray(vectorizer.get_feature_names_out())

    keywords = {}
    for row_idx, sid_token in enumerate(tokens):
        row = matrix.getrow(row_idx).toarray().ravel()
        best = row.argsort()[::-1]
        words = [terms[idx] for idx in best[:top_m] if row[idx] > 0]
        keywords[sid_token] = words
    return keywords
