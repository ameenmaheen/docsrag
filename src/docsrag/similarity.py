from __future__ import annotations

import numpy as np


def cosine_similarity(a, b) -> float:
    # Similarity between two single vectors.
    a = np.asarray(a, dtype=np.float32)  # make sure we have NumPy arrays
    b = np.asarray(b, dtype=np.float32)
    denom = np.linalg.norm(a) * np.linalg.norm(b)  # |a| x |b|
    if denom == 0:
        return 0.0  # an all-zero vector has no direction, so treat it as unrelated
    return float(np.dot(a, b) / denom)  # (a . b) / (|a| x |b|)


def cosine_scores(query_vec, doc_matrix) -> np.ndarray:
    # Similarity between ONE query and MANY documents in one go.
    # doc_matrix has shape (n_docs, dim); the result has shape (n_docs,).
    q = np.asarray(query_vec, dtype=np.float32)
    d = np.asarray(doc_matrix, dtype=np.float32)
    d_norms = np.linalg.norm(d, axis=1)  # the length of every row, shape (n_docs,)
    denom = d_norms * np.linalg.norm(q)  # |doc| x |query| for every row
    denom[denom == 0] = 1.0              # avoid dividing by zero (those scores are 0 anyway)
    return (d @ q) / denom               # d @ q = the dot product of every row with q


def top_k(scores, k: int = 5) -> list[tuple[int, float]]:
    # The k best (index, score) pairs, highest score first.
    scores = np.asarray(scores)
    k = max(0, min(k, len(scores)))  # never ask for more items than exist
    # argsort sorts from lowest to highest; negating the scores flips that, so
    # the highest score comes first. 'stable' keeps ties in a predictable order.
    order = np.argsort(-scores, kind='stable')[:k]
    return [(int(i), float(scores[i])) for i in order]