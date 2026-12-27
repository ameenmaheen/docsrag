# Phase 1 · Day 5: Embeddings and Similarity Search

*Self-contained study guide, about 1.5 hours. It builds on your Day 1–4 project. Every code block has comments, and each class and function is explained afterwards.*

## Today’s goal

By the end of today you will have:

1. Understood what an **embedding** is and what **cosine similarity** measures.
2. Loaded a small embedding model (`all-MiniLM-L6-v2`) behind an `Embedder` interface.
3. Written cosine similarity and top-k search **by hand in NumPy**.
4. Embedded \~20 practice paragraphs (plus your own real ones), run 6 queries, and **recorded where search fails**. This is the failure list that drives the work on Days 6–10.

## Time plan

- 0:00–0:15: Part 1, concepts
- 0:15–0:30: Part 2, install and `embed.py`
- 0:30–0:45: Part 3, `similarity.py`
- 0:45–0:55: Part 4, warm-up script
- 0:55–1:15: Part 5, the search experiment
- 1:15–1:30: Part 6, tests and wrap-up

## Files you will touch today

```text
src/docsrag/embed.py               # new: the Embedder interface and the MiniLM wrapper
src/docsrag/similarity.py          # new: cosine similarity and top-k, by hand
scratch/embed_basics.py            # new: warm-up
scratch/sample_paragraphs.py       # new: 20 practice paragraphs
scratch/search_demo.py             # new: the experiment
data/paragraphs.txt                # optional: your own real paragraphs
tests/test_similarity.py           # new
```

Install first (this also installs PyTorch, so expect a large download): `uv add sentence-transformers numpy`

---

## Part 1: Concepts (15 min)

### 1.1 What an embedding is

An **embedding** is a list of numbers (a **vector**) that represents the *meaning* of a text. Your model turns every text into **384 numbers**. Texts with similar meaning get vectors that point in similar directions, even when they share no words. “The cat sat on the mat” and “A kitten is resting on the rug” end up close together; “Quarterly revenue grew” ends up far away.

Think of a map of meaning: every text is a point, and nearby points mean similar things. A real map has 2 coordinates, this one has 384.

### 1.2 Cosine similarity

To compare two vectors we measure the **angle** between them:

```text
cosine(a, b) = (a · b) / (|a| × |b|)

a · b  = multiply matching numbers and add them up (the dot product)
|a|    = the length of a = square root of the sum of its squared numbers
```

The result is between -1 and 1. **1** means the same direction (very similar), **0** means unrelated, **-1** means opposite. Dividing by the lengths means only the direction matters, not how long the vector is. Tiny example: `a = [1, 0]` and `b = [1, 1]` give `1 / (1 × 1.414) = 0.707`, an angle of 45 degrees.

### 1.3 Normalized vectors

If every vector is scaled to length 1 (**normalized**), the two lengths in the formula are both 1, and cosine similarity is just the dot product. Our embedder normalizes on purpose. We still write a general version that does not assume it, so it is safe with any vectors.

### 1.4 Semantic search

1. Embed every document once and keep the vectors as a matrix (one row per document).
2. Embed the query with the **same** model.
3. Compute the similarity between the query vector and every row.
4. Return the **top k** highest scores.

That is the whole retrieval step. Everything later (chunking, vector databases, rerankers) improves or speeds up these four steps.

### 1.5 What embeddings are good and bad at

- **Good:** synonyms and paraphrases (“start faster” vs “load lazily at startup”), questions that use different words than the document.
- **Weak:** exact identifiers and version numbers (`API level 27`), negation (“needs calibration data” vs “does not need calibration data”), and near-duplicate topics (two paragraphs about different quantization types look almost the same).
- **Blind spot:** search *always* returns the top k, even when nothing in the corpus answers the question. A similarity score is not a probability of being right.
- **Length limit:** the model reads only the first \~256 word pieces of a text and ignores the rest. Long paragraphs lose their tail. This is why chunk size matters on Day 6.

These weaknesses are the reasons for hybrid search on Day 10 and the “not found” rule on Day 7.

### 1.6 Why a local model

MiniLM is small (about 22 million parameters) and runs on a CPU. In Phase 2 you will export it to ONNX and run it on Android. That is why it sits behind an `Embedder` interface now: the rest of the app will not care which implementation is used.

---

## Part 2: `src/docsrag/embed.py` (15 min)

```python
from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    # The interface: anything with an embed() method that turns a list of texts
    # into a 2-D array (one row per text) counts as an Embedder.
    def embed(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    # The real implementation, using the sentence-transformers library.
    def __init__(self, model_name: str = 'sentence-transformers/all-MiniLM-L6-v2') -> None:
        # Imported here instead of at the top of the file: loading PyTorch is slow,
        # and code or tests that only use a fake embedder should not have to pay for it.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        # The first run downloads the model (about 90 MB) and caches it on disk.
        self._model = SentenceTransformer(model_name)

    @property
    def dim(self) -> int:
        # How many numbers each embedding has (384 for MiniLM).
        return self._model.get_sentence_embedding_dimension()

    @property
    def max_seq_length(self) -> int:
        # The longest input, in word pieces, the model reads. Longer texts are cut off.
        return self._model.max_seq_length

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,  # scale every vector to length 1
            batch_size=32,              # process 32 texts at a time
            show_progress_bar=False,
            convert_to_numpy=True,      # return a NumPy array, not a PyTorch tensor
        )
        # float32 is half the memory of float64 and plenty precise for similarity
        return vectors.astype(np.float32)
```

### Explanation

**`Embedder` (a `Protocol`)**

- The same idea as `Generator` from Day 1: an interface defined by shape. Any class with `embed(texts) -> array` qualifies, with no inheritance. Later you will add an ONNX or on-device embedder, and your retrieval code will not change.

**`SentenceTransformerEmbedder`**

- **`__init__`:** stores the model name and loads the model. The `import` is placed inside on purpose (a *lazy import*), so `import docsrag.embed` stays fast.
- **`dim` and `max_seq_length`:** read-only properties (`@property`) that look like fields. You will print them to see the model’s limits.
- **`embed(texts)`:** the only method the interface requires. It takes a list of strings and returns a NumPy array of shape **(number of texts, 384)**. `normalize_embeddings=True` makes each row length 1. `batch_size` is how many texts go through the model together, which is faster than one at a time.
- **`astype(np.float32)`** converts the numbers to a smaller number format to save memory.

---

## Part 3: `src/docsrag/similarity.py` (15 min)

This is the “by hand in NumPy” part. NumPy is a library for fast math on arrays, and a vector is simply a 1-D array.

```python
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
```

### Explanation

**`cosine_similarity(a, b)`**

- The formula from section 1.2, line by line: `np.dot` multiplies matching numbers and adds them, `np.linalg.norm` is the vector length, and dividing gives the cosine. The `denom == 0` check prevents a division by zero.

**`cosine_scores(query_vec, doc_matrix)`**

- Does the same for every document at once, with no Python loop, which is far faster.
- **`axis=1`** means “do this along each row”, so you get one length per document.
- **`d @ q`** is matrix-times-vector: the dot product of every row with the query, as one operation.
- The two steps (`d_norms * q_norm`, then dividing) apply the formula to all rows together.

**`top_k(scores, k)`**

- Picks the best k. `np.argsort` returns the *positions* that would sort the array; we negate so the largest comes first, then slice `[:k]`. It returns `(document index, score)` pairs so you can look up the text.

---

## Part 4: Warm-up `scratch/embed_basics.py` (10 min)

```python
import numpy as np

from docsrag.embed import SentenceTransformerEmbedder
from docsrag.similarity import cosine_similarity

# 1. The formula by hand on tiny 2-D vectors, with no helper functions
a = np.array([1.0, 0.0])
b = np.array([1.0, 1.0])
manual = (a * b).sum() / (np.sqrt((a * a).sum()) * np.sqrt((b * b).sum()))
print('by hand:', round(float(manual), 3), '(expected 0.707)')

# 2. Load the model and look at its limits (the first run downloads it, so it is slow)
emb = SentenceTransformerEmbedder()
print('model:', emb.model_name, '| dimensions:', emb.dim, '| max length:', emb.max_seq_length)

# 3. Embed a few sentences: two about animals, one about money, two about acceleration
sentences = [
    'The cat sat on the mat.',
    'A kitten is resting on the rug.',
    'Quarterly revenue grew by ten percent.',
    'The GPU delegate speeds up inference.',
    'Hardware acceleration makes model execution faster.',
]
vectors = emb.embed(sentences)
print('shape:', vectors.shape)  # (5, 384): five texts, 384 numbers each
print('first 5 numbers of vector 0:', vectors[0][:5])
print('length of vector 0:', float(np.linalg.norm(vectors[0])))  # about 1.0 (normalized)

# 4. Similarity of every pair, written once per pair (i < j)
for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        score = cosine_similarity(vectors[i], vectors[j])
        print(f'{score:.2f}  {sentences[i][:28]!r} vs {sentences[j][:28]!r}')
```

Run it with `uv run python scratch/embed_basics.py`.

**Before you run it, predict** which pair will have the highest score and which the lowest. Then compare.

**Questions:**

1. Does “cat on the mat” vs “kitten on the rug” score high, although they share no important words except “on the”?
2. How high is the “unrelated” pair (cat vs revenue)? Is it close to 0 or clearly above? Write the number down, since it will matter for the “not found” threshold on Day 7.
3. What is `max length`? Roughly how many words is that?

---

## Part 5: The search experiment (20 min)

### 5.1 Practice paragraphs

These are **made-up practice text**, not official documentation. Create `scratch/sample_paragraphs.py`:

```python
# 20 practice paragraphs about on-device ML on Android (made up for practice).
# Each list position is the paragraph number used in the search results.
SAMPLE = [
    'The GPU delegate runs supported operations on the device graphics processor. It speeds up large convolutional models but may add overhead for tiny models.',
    'NNAPI is the Android neural networks API. It lets the runtime hand work to accelerators such as NPUs, DSPs and GPUs through vendor drivers.',
    'The Hexagon delegate is deprecated. New projects should use the NNAPI delegate or the GPU delegate instead.',
    'XNNPACK is an optimized CPU backend for floating point and quantized models. It is often enabled by default on the CPU path.',
    'Post-training INT8 quantization shrinks a model to about a quarter of its float32 size and usually speeds up CPU inference, at the cost of some accuracy.',
    'Dynamic range quantization stores weights as 8-bit integers but keeps activations in floating point, so no calibration dataset is needed.',
    'Full integer quantization needs a representative dataset so the converter can calibrate activation ranges for every layer.',
    'FP16 quantization halves the model size and works well with the GPU delegate, with little accuracy loss.',
    'Memory-mapping the model file lets the system load pages lazily and share them between processes, which lowers peak memory use at startup.',
    'Allocate input and output buffers once and reuse them in the inference loop. Allocating new arrays per frame triggers garbage collection pauses.',
    'Setting too many interpreter threads can hurt throughput on devices with few big cores, because threads compete for the same cores.',
    'Large model files should be delivered with Play Asset Delivery instead of being bundled into the APK, to keep the install size small.',
    'Run inference on a background thread. Blocking the main thread for more than a few frames causes visible jank in the user interface.',
    'A partial wake lock keeps the CPU running while the screen is off. Hold it only for the duration of the work and always release it.',
    'Batching several inference requests together reduces how often the radio and the CPU wake up, which saves battery on long running tasks.',
    'Foreground services must show a notification. Use them for work the user is aware of, such as live camera analysis.',
    'WorkManager schedules deferrable background work and respects battery optimizations such as Doze mode.',
    'ONNX Runtime Mobile uses execution providers to run models on different hardware. The NNAPI and XNNPACK providers are common on Android.',
    'The first inference call is slower because the runtime builds its execution plan and the delegate compiles kernels. Warm up the model before measuring latency.',
    'Benchmark on real devices rather than emulators, and report median and 95th percentile latency instead of a single average.',
]
```

### 5.2 The search script

Create `scratch/search_demo.py`:

```python
import time
from pathlib import Path

from sample_paragraphs import SAMPLE  # works because this file sits next to the script

from docsrag.embed import SentenceTransformerEmbedder
from docsrag.similarity import cosine_scores, top_k


def load_extra(path: str = 'data/paragraphs.txt') -> list[str]:
    # Optional: your own real paragraphs, separated by a blank line.
    p = Path(path)
    if not p.exists():
        return []  # no file is fine, we just use the practice paragraphs
    blocks = p.read_text(encoding='utf-8').split('\n\n')  # split where a blank line is
    return [b.strip() for b in blocks if len(b.strip()) > 40]  # drop tiny fragments


paragraphs = SAMPLE + load_extra()
print(len(paragraphs), 'paragraphs')

emb = SentenceTransformerEmbedder()

start = time.perf_counter()
matrix = emb.embed(paragraphs)  # shape (number of paragraphs, 384): embedded ONCE
print(f'embedded in {time.perf_counter() - start:.2f}s, matrix shape {matrix.shape}')

QUERIES = [
    'How do I make the app start faster when loading a big model?',
    'Why is my first inference slow?',
    'Which delegate should I use instead of Hexagon?',
    'Does dynamic range quantization need calibration data?',
    'How can I save battery?',
    'What does API level 27 require?',  # nothing in the corpus answers this one
]

for q in QUERIES:
    q_vec = emb.embed([q])[0]  # embed returns a 2-D array, [0] takes the single row
    scores = cosine_scores(q_vec, matrix)  # one score per paragraph
    print()
    print('Q:', q)
    for idx, score in top_k(scores, k=5):
        print(f'  {score:.3f}  [{idx:2}] {paragraphs[idx][:90]}')
```

Run it with `uv run python scratch/search_demo.py`.

### 5.3 Adding your real paragraphs (reaching 50)

Your plan asks for about 50 paragraphs. Create `data/paragraphs.txt` and paste about 30 real paragraphs from the docs you will use in the project (LiteRT, Android NNAPI and performance pages, ONNX Runtime), **separated by a blank line**. Rerun the script and add 2–3 queries of your own about those pages. This also starts the corpus you need on Day 6.

### 5.4 Record what you see

For each query, fill in a row in your notes:

| Query | Right paragraph found? | Its rank (1–5 or miss) | Top score | Failure type |
| --- | --- | --- | --- | --- |
| faster startup |  |  |  |  |
| first inference slow |  |  |  |  |
| instead of Hexagon |  |  |  |  |
| dynamic range calibration |  |  |  |  |
| save battery |  |  |  |  |
| API level 27 (no answer) | n/a | n/a |  |  |

**What you will probably see, and what it means:**

- **Startup query:** the right paragraph (memory-mapping) should rank high even though it shares few words with the query. This is the semantic strength.
- **Hexagon query:** easy, because the identifier appears in the text.
- **Calibration query:** the “dynamic range” and “full integer” paragraphs are close competitors. If the wrong one ranks first, that is **near-duplicate confusion**, and the paragraph that says “no calibration needed” is the correct one.
- **Battery query:** broad, so several paragraphs are partly relevant. Is any single “best” answer clear?
- **API level 27 query:** nothing is right, yet you still get 5 results with real-looking scores. This is the **always returns something** problem.

**Exercises:**

1. Compare the top score of the unanswerable query with the top scores of the answerable ones. Is there a number that separates them? Write both ranges down. You will use this on Day 7.
2. Rewrite one failing query with the exact words from the paragraph. Does it now rank first? What does that tell you about queries vs documents?
3. Look at the lowest-ranked results of any query. Are they clearly irrelevant, or do high scores appear for unrelated text?

---

## Part 6: Tests and wrap-up (15 min)

The tests use no model, because the math and search logic can be tested with tiny arrays and a **fake embedder**.

Create `tests/test_similarity.py`:

```python
import numpy as np
import pytest

from docsrag.similarity import cosine_scores, cosine_similarity, top_k


def test_identical_vectors_score_one():
    assert cosine_similarity([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_orthogonal_vectors_score_zero():
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)


def test_opposite_vectors_score_minus_one():
    assert cosine_similarity([1, 2], [-1, -2]) == pytest.approx(-1.0)


def test_length_does_not_matter():
    # only the direction counts: scaling a vector must not change the score
    assert cosine_similarity([1, 2], [5, 10]) == pytest.approx(1.0)


def test_zero_vector_scores_zero():
    assert cosine_similarity([0, 0], [1, 2]) == 0.0


def test_cosine_scores_match_one_by_one():
    rng = np.random.default_rng(0)  # fixed seed, so the numbers are the same every run
    docs = rng.normal(size=(6, 8)).astype(np.float32)
    query = rng.normal(size=8).astype(np.float32)
    scores = cosine_scores(query, docs)
    for i in range(6):
        assert scores[i] == pytest.approx(cosine_similarity(query, docs[i]), abs=1e-5)


def test_top_k_is_sorted_highest_first():
    result = top_k([0.1, 0.9, 0.5, 0.7], k=3)
    assert [i for i, _ in result] == [1, 3, 2]
    assert result[0][1] == pytest.approx(0.9)


def test_top_k_larger_than_the_list_returns_everything():
    assert len(top_k([0.2, 0.4], k=10)) == 2


class KeywordEmbedder:
    # A fake Embedder: dimension i counts how often keyword i appears in the text.
    KEYWORDS = ['gpu', 'quantization', 'battery']

    def embed(self, texts):
        rows = [[t.lower().count(k) for k in self.KEYWORDS] for t in texts]
        return np.array(rows, dtype=np.float32)


def test_search_finds_the_matching_document_with_a_fake_embedder():
    emb = KeywordEmbedder()
    docs = ['gpu delegate and gpu memory', 'int8 quantization basics', 'battery saving tips']
    matrix = emb.embed(docs)
    query_vec = emb.embed(['quantization'])[0]
    best_index, _ = top_k(cosine_scores(query_vec, matrix), k=1)[0]
    assert best_index == 1
```

Run `uv run pytest -q` and `uv run ruff check .`.

**What the tests teach:**

- The first five tests pin down the **meaning** of cosine similarity with cases whose answers you know (1, 0, -1, scale-free, zero vector).
- `test_cosine_scores_match_one_by_one` checks that the fast matrix version agrees with the simple one-pair version. This is a standard way to test an optimized function against a slow, obviously-correct one.
- `KeywordEmbedder` is a **fake `Embedder`**. Because retrieval depends on the interface, the whole search path can be tested without loading PyTorch or downloading a model.

### Done when

- [ ] `embed.py` and `similarity.py` exist and you can explain each function
- [ ] You ran the warm-up and noted the cat-vs-revenue score
- [ ] You ran the 6-query search, filled in the table and identified at least 3 failure types
- [ ] You compared the top score of the unanswerable query with the answerable ones
- [ ] Tests and ruff are clean, then commit and push:

```powershell
git add .
git commit -m 'Day 5: embedder interface, cosine similarity and top-k search, experiments'
git push
```

### Self-check questions

1. What does an embedding represent? *(The meaning of a text as a list of numbers, so similar meanings give nearby vectors.)*
2. Why divide by the vector lengths in cosine similarity? *(So only the direction counts, not the size of the vectors.)*
3. Why normalize embeddings? *(Then cosine similarity equals the dot product, which is simpler and faster.)*
4. Why does search return results even for a question the corpus cannot answer? *(It just ranks by similarity and returns the top k; a score is not a proof of relevance.)*
5. Why is the embedder behind a Protocol? *(So you can swap in an ONNX or on-device embedder in Phase 2 without touching the search code.)*
6. Which kinds of queries are hard for embeddings? *(Exact identifiers, numbers, negation, and near-duplicate topics.)*

### Troubleshooting

- **The install takes very long:** `sentence-transformers` brings PyTorch (large). It is a one-time cost.
- **A warning about symlinks or the Hugging Face cache on Windows:** harmless. It only means the cache uses more disk space.
- **First run is slow:** it downloads the model and imports PyTorch. Later runs are faster.
- **`ModuleNotFoundError: sample_paragraphs`:** run the script as `uv run python scratch/search_demo.py` from the project root, and check that the file is in `scratch/`.
- **All scores look high (above 0.5):** normal for short, related texts. Compare the *relative* order and gaps, not absolute numbers.

---

## Tomorrow: Day 6 preview

Ingestion and chunking (a 4-hour weekend block). You will build the full pipeline: load files, clean, chunk, embed and save the index to disk. You will implement two chunkers (fixed size with overlap, and Markdown heading-aware) and compare them on 10 queries. Today’s failure list tells you what to look for. Start collecting 30–60 pages of docs as Markdown or text now.
