"""Brute-force vector index with a not-found threshold."""
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from docsrag.chunk import Chunk

# Any function that turns texts into vectors, so the model stays swappable.
EmbedFn = Callable[[list[str]], list[list[float]]]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def to_unit(vector: list[float]) -> list[float]:
    """Scale a vector to length 1."""
    length = math.hypot(*vector)
    if length == 0:
        raise ValueError("cannot normalise a zero vector")
    return [value / length for value in vector]


class VectorIndex:
    """Chunks and their unit vectors, held in memory."""

    def __init__(self, chunks: list[Chunk], vectors: list[list[float]]):
        if len(chunks) != len(vectors):
            raise ValueError("need exactly one vector per chunk")
        self.chunks = chunks
        self.vectors = [to_unit(v) for v in vectors]

    @classmethod
    def build(cls, chunks: list[Chunk], embed: EmbedFn, batch_size: int = 32):
        """Embed all chunks in batches."""
        vectors: list[list[float]] = []
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors.extend(embed([c.embed_text for c in batch]))
        return cls(chunks, vectors)

    def search(self, query: list[float], k: int = 4) -> list[Hit]:
        """Return the k most similar chunks, best first."""
        unit = to_unit(query)
        hits = [
            Hit(chunk, sum(a * b for a, b in zip(unit, vector, strict=True)))
            for chunk, vector in zip(self.chunks, self.vectors)
        ]
        return sorted(hits, key=lambda h: h.score, reverse=True)[:k]

    def save(self, path: Path, model: str) -> None:
        """Store chunks, vectors and the model that produced them."""
        data = {
            "model": model,
            "chunks": [asdict(c) for c in self.chunks],
            "vectors": self.vectors,
        }
        path.write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, model: str):
        """Load an index, rejecting one built with another model."""
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["model"] != model:
            raise ValueError(f"index was built with {data['model']}, rebuild it")
        return cls([Chunk(**c) for c in data["chunks"]], data["vectors"])


def retrieve(
    index: VectorIndex, embed: EmbedFn, question: str, threshold: float, k: int = 4
) -> list[Hit]:
    """Top-k hits at or above threshold. An empty list means not found."""
    if not question.strip():
        return []
    hits = index.search(embed([question])[0], k)
    return [h for h in hits if h.score >= threshold]