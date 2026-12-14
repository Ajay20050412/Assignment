"""Normalized cosine similarity search over agent interest/preference vectors."""

from typing import Sequence

import numpy as np


def cosine_search(
    query_embedding: Sequence[float],
    candidates: Sequence[tuple[str, Sequence[float]]],
    top_k: int = 50,
) -> list[tuple[str, float]]:
    """
    Compute Stage 2 dense cosine similarity S_dense in [0, 1] across candidate vectors.

    Uses vectorized NumPy matrix multiplication for sub-millisecond ANN ranking in local mode,
    mirroring pgvector HNSW `1 - (embedding <=> query)` cosine similarity semantics.
    """
    if not candidates or not query_embedding:
        return []

    query = np.asarray(query_embedding, dtype=np.float32)
    q_norm = float(np.linalg.norm(query))
    if q_norm == 0.0:
        return [(agent_id, 0.0) for agent_id, _ in candidates[:top_k]]
    query = query / q_norm

    valid_ids: list[str] = []
    vectors: list[np.ndarray] = []
    for agent_id, vec in candidates:
        if not vec or len(vec) != len(query_embedding):
            continue
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        valid_ids.append(agent_id)
        vectors.append(arr)

    if not valid_ids:
        return []

    matrix = np.vstack(vectors)
    raw_scores = matrix @ query
    clipped = np.clip(raw_scores, 0.0, 1.0)

    paired = [(valid_ids[idx], float(clipped[idx])) for idx in range(len(valid_ids))]
    paired.sort(key=lambda item: item[1], reverse=True)
    return paired[:top_k]
