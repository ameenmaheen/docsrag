# Phase 1, Day 7: Retrieval and the not-found threshold

Study guide · builds on the Day 6 chunks

## Goal

Embed `data/chunks.jsonl`, return the top-k chunks for a question, and return nothing when no chunk scores high enough.

## Concepts

- **Index:** embed each chunk once and save the vectors. Only the question is embedded at query time.
- **Brute force is enough:** with a few thousand chunks, comparing against every vector is simple and exact.
- **Unit vectors:** after scaling to length 1, the dot product equals cosine similarity.
- **Threshold:** top-k always returns something, even for nonsense. A minimum score lets the app say “not found”. The value depends on the embedding model and corpus, so measure it.
- **Metrics:** hit@4 is the share of answerable questions whose expected file appears in the top 4.

## Setup

Day 7 embeds text with `all-MiniLM-L6-v2`, which runs inside Python through `sentence-transformers`. Install the libraries:

```powershell
uv add sentence-transformers numpy pypdf
```

`sentence-transformers` also installs PyTorch, so the download is large. Then check which source files you have:

```powershell
ls src/docsrag
```

Day 7 needs three source files:

| File | Where the code is |
| --- | --- |
| `ingest.py` | Day 6 guide |
| `chunk.py` | Day 6 guide |
| `embed.py` | Below (it comes from Day 5, not Day 6) |

Create any that the listing does not show.

### Create `src/docsrag/embed.py`

Skip this if the file exists.

```python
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
```

- `Embedder` is the interface, so another model can replace this one later.
- `SentenceTransformerEmbedder` implements it. `__init__` loads MiniLM, `max_seq_length` reports the input limit and `embed` turns texts into vectors.

Test it. You should see `(1, 384)`:

```powershell
uv run python -c "from docsrag.embed import SentenceTransformerEmbedder as E; print(E().embed(['hello']).shape)"
```

### The search index

- **`data/index.json`** is a file the evaluation script creates. It stores each chunk, its vector and the model name, so a later app can search without embedding every chunk again. You never edit it.

Add `data/index.json` to `.gitignore`, because it can be regenerated.

## Code

Create `src/docsrag/retrieve.py`:

```python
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
```

**What each part does**

- `EmbedFn` describes the only thing retrieval needs from an embedder.
- `Hit` pairs a chunk with its score.
- `to_unit` normalises a vector and rejects an all-zero one.
- `VectorIndex` holds the data. `build` embeds in batches, `search` ranks every chunk, `save` writes the index and `load` checks the model name. Rebuild after your documents change, as `load` cannot detect that.
- `retrieve` applies the threshold and handles a blank question.

## Tests

Create `tests/test_retrieve.py`:

```python
from docsrag.chunk import Chunk
from docsrag.retrieve import VectorIndex, retrieve


def fake_embed(texts):
    """Two-dimensional stand-in for a real model."""
    return [[1.0, 0.0] if "cat" in t else [0.0, 1.0] for t in texts]


def make_index():
    chunks = [
        Chunk("a#0000", "a", 0, "", "tax report"),
        Chunk("b#0000", "b", 0, "", "cat care"),
    ]
    return VectorIndex.build(chunks, fake_embed, batch_size=1)


def test_best_match_passes_threshold():
    hits = retrieve(make_index(), fake_embed, "my cat", threshold=0.5)
    assert [h.chunk.source for h in hits] == ["b"]


def test_nothing_above_threshold():
    assert retrieve(make_index(), fake_embed, "cat", threshold=1.1) == []


def test_save_and_load(tmp_path):
    index = make_index()
    index.save(tmp_path / "i.json", "fake")
    loaded = VectorIndex.load(tmp_path / "i.json", "fake")
    assert loaded.chunks == index.chunks
```

- `fake_embed` makes results predictable without Ollama.
- `make_index` builds a two-chunk index.
- The three tests cover ranking with filtering, the not-found case and persistence.

```powershell
uv run pytest tests/test_retrieve.py -v
```

## Questions file

Create `data/questions.json` with at least 10 answerable and 5 unanswerable questions. Use `null` as the source for unanswerable ones. Include a few that are near your topic but not covered, as these are the hard cases.

```json
[
  {"q": "How do I install the tool?", "source": "guide.md"},
  {"q": "Who won the 1998 World Cup?", "source": null}
]
```

## Calibration script

Create `scratch/day07_eval.py`:

```python
import json
from pathlib import Path

from docsrag.chunk import load_chunks
from docsrag.embed import SentenceTransformerEmbedder
from docsrag.retrieve import VectorIndex

emb = SentenceTransformerEmbedder()


def embed(texts: list[str]) -> list[list[float]]:
    """Adapt the embedder: NumPy array to plain lists for JSON."""
    return emb.embed(texts).tolist()


chunks = load_chunks(Path("data/chunks.jsonl"))

# Text past the model's limit is silently ignored, so count it first.
tokenizer = emb._model.tokenizer
too_long = sum(
    len(tokenizer(c.embed_text)["input_ids"]) > emb.max_seq_length for c in chunks
)
print(f"chunks over {emb.max_seq_length} tokens: {too_long}/{len(chunks)}")

index = VectorIndex.build(chunks, embed)
index.save(Path("data/index.json"), emb.model_name)

good, bad, found = [], [], 0
for item in json.loads(Path("data/questions.json").read_text(encoding="utf-8-sig")):
    hits = index.search(embed([item["q"]])[0])
    top = hits[0].score
    print(f"{top:.3f} {item['source']} <- {hits[0].chunk.id} | {item['q']}")
    if item["source"] is None:
        bad.append(top)
    else:
        good.append(top)
        found += any(h.chunk.source == item["source"] for h in hits)

print(f"hit@4: {found}/{len(good)}")
print(f"lowest answerable={min(good):.3f} highest unanswerable={max(bad):.3f}")
if min(good) > max(bad):
    print(f"suggested threshold: {(min(good) + max(bad)) / 2:.3f}")
else:
    print("scores overlap: choose which mistake you prefer")
```

`embed` wraps the embedder in embed.py and returns plain lists, which `retrieve.py` can save as JSON. The rest of the script checks chunk lengths, builds the index, scores each question and reports hit@4 and the score gap.

### Generate the chunks first

The evaluation script reads `data/chunks.jsonl`. Put your documents in `data/docs`, then create `scratch/day07_chunks.py`:

```python
from pathlib import Path

from docsrag.chunk import chunk_document, save_chunks
from docsrag.ingest import load_documents

chunks = []
for doc in load_documents(Path("data/docs")):
    # MiniLM reads about 256 word pieces, so keep chunks small.
    chunks.extend(chunk_document(doc, max_chars=800, overlap=120))

save_chunks(chunks, Path("data/chunks.jsonl"))
print(f"saved {len(chunks)} chunks")
```

This script has no functions of its own: it loads, chunks and saves. Run it from the repo root:

```powershell
uv run python scratch/day07_chunks.py
```

Add `data/chunks.jsonl` to `.gitignore`. Rerun the script after changing your documents.

### Run the evaluation

```powershell
uv run python scratch/day07_eval.py
```

## Exercises

1. If the scores overlap, pick a threshold. A low one lets weak context through, and a high one refuses real questions.
2. Add a question that uses an exact identifier or version number, which embeddings often handle poorly. Check whether the right chunk is found.
3. Read the top chunk for each miss. Decide whether chunking, the question or the model caused it.

## num\_ctx rule for the next step

Your experiment showed 4878 tokens cut to 1026 at `num_ctx` 2048, with no error. When you build the answer prompt, set `num_ctx` explicitly and keep the estimated prompt plus answer size below it. A sharp drop in `prompt_eval_count` compared with your estimate is a warning sign.

## Commit

```powershell
git add .gitignore pyproject.toml uv.lock src/docsrag/embed.py src/docsrag/retrieve.py tests/test_retrieve.py scratch/day07_chunks.py scratch/day07_eval.py data/questions.json
git commit -m 'Day 7: retrieval with not-found threshold'
git push
```

If Git ignores `data/questions.json`, decide whether you want it in the repo before forcing it.

## Done checklist

- [ ] Tests pass
- [ ] Index built from your chunks
- [ ] hit@4 and both boundary scores recorded
- [ ] Threshold chosen, with a reason
- [ ] Committed and pushed

## Self-check questions

1. Why can’t you reuse a threshold after changing the embedding model?
2. Why can a high similarity score still come from a chunk that doesn’t answer the question?
3. When would brute-force search stop being good enough?

## Troubleshooting

| Symptom | Likely cause and fix |
| --- | --- |
| `index was built with ...` | The model name changed. Rebuild the index. |
| All scores look similar | Normal for some models. Judge by ranking and the gap, not the absolute value. |
| `FileNotFoundError` | Run from the repo root, after the chunking step. |
