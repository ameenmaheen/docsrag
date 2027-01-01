from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    # Anything with this method counts as an embedder.
    def embed(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = 'sentence-transformers/all-MiniLM-L6-v2') -> None:
        # Imported here because loading PyTorch is slow.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)  # downloads on first use

    @property
    def max_seq_length(self) -> int:
        # Longer inputs than this are cut off.
        return self._model.max_seq_length

    def embed(self, texts: list[str]) -> np.ndarray:
        # One row per text, each scaled to length 1.
        vectors = self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        )
        return vectors.astype(np.float32)