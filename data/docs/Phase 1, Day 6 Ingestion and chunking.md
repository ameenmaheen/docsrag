# Phase 1, Day 6: Ingestion and chunking

Study guide · 4-hour weekend block

## Goal and time plan

Turn a folder of documents into clean, size-bounded chunks with source metadata, saved as `data/chunks.jsonl`. Day 7 embeds and searches that file.

| Block | Time | Work |
| --- | --- | --- |
| 1 | 30 min | Concepts, corpus, setup |
| 2 | 45 min | `ingest.py` and its tests |
| 3 | 90 min | `chunk.py` and its tests |
| 4 | 45 min | Chunk report and inspection |
| 5 | 30 min | `num_ctx` truncation experiment, commit |

## Concepts

- **Why chunk:** one embedding for a whole file blurs many topics together, and you can only fit a few passages into the prompt.
- **Size trade-off:** small chunks match precisely but lose context. Large chunks keep context but dilute the match and use more of `num_ctx`.
- **Overlap:** repeating the end of one chunk at the start of the next keeps a fact that straddles the boundary readable.
- **Structure first:** split on headings, then paragraphs, then sentences, and cut mid-sentence only as a last resort.
- **Metadata:** source and heading path let the answer cite where it came from.
- **Budget:** the defaults are 1200 characters with 200 overlap. For English, that is very roughly 300 tokens, so 4 retrieved chunks are about 1200 tokens plus system prompt, question and answer. Code and non-English text can use more tokens per character.

## Setup

```powershell
uv add pypdf
New-Item -ItemType Directory -Force data/docs
```

Put 5 to 15 `.md`, `.txt` or `.pdf` files in `data/docs`. Pick material you know well, such as your own notes or public Android docs, so you can judge the answers later. Keep employer material out of a GitHub repo. Add this line to `.gitignore`:

```text
data/chunks.jsonl
```

## Code: ingestion

Create `src/docsrag/ingest.py`:

```python
"""Load documents from disk and normalise their text."""
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED = {".md", ".txt", ".pdf"}


@dataclass(frozen=True)
class Document:
    source: str  # path relative to the corpus root, used for citations
    text: str


def normalize_text(text: str) -> str:
    """Make line endings and blank lines consistent across files."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Trailing spaces would stop blank lines from looking blank.
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    # Three or more newlines carry no more meaning than two.
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_document(path: Path, root: Path) -> Document:
    """Read one supported file into a Document."""
    if path.suffix.lower() == ".pdf":
        pages = PdfReader(path).pages
        raw = "\n\n".join(page.extract_text() or "" for page in pages)
    else:
        # utf-8-sig also strips the BOM that some Windows editors add.
        raw = path.read_text(encoding="utf-8-sig")
    return Document(path.relative_to(root).as_posix(), normalize_text(raw))


def load_documents(root: Path) -> list[Document]:
    """Load every supported, non-empty file under root in a stable order."""
    if not root.is_dir():
        raise FileNotFoundError(f"Corpus folder not found: {root}")
    docs = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            doc = load_document(path, root)
            if doc.text:
                docs.append(doc)
            else:
                print(f"warning: no text in {path}")
    return docs
```

**What each part does**

- `Document` is an immutable record of one file’s name and text.
- `normalize_text` removes formatting noise so the chunker can rely on `\n\n` as a paragraph break.
- `load_document` picks the reader by file extension and returns normalised text with a relative source path.
- `load_documents` walks the folder in sorted order, so chunk IDs stay the same between runs on unchanged files. It warns about empty results, which often means a scanned PDF.

## Code: chunking

Create `src/docsrag/chunk.py`:

````python
"""Structure-aware chunking with overlap."""
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from docsrag.ingest import Document

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class Chunk:
    id: str       # e.g. "notes.md#0003"
    source: str
    index: int    # position within the source document
    heading: str  # e.g. "Guide > Install", empty if none
    text: str

    @property
    def embed_text(self) -> str:
        """Text to embed: the heading gives a short chunk its topic."""
        return f"{self.heading}\n{self.text}" if self.heading else self.text


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown into (heading path, body) pairs."""
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []  # open headings as (level, title)
    body: list[str] = []
    in_fence = False

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            path = " > ".join(title for _, title in stack)
            sections.append((path, content))
        body.clear()

    for line in text.split("\n"):
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
        # A '#' inside a code block is a comment, not a heading.
        match = None if in_fence else HEADING.match(line)
        if not match:
            body.append(line)
            continue
        flush()  # save the previous section under its own path
        level = len(match.group(1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, match.group(2).strip()))
    flush()
    return sections


def hard_split(text: str, limit: int) -> list[str]:
    """Last resort: split on words, slicing words longer than limit."""
    pieces: list[str] = []
    current = ""
    for word in text.split():
        while len(word) > limit:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:limit])
            word = word[limit:]
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= limit:
            current = candidate
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def split_units(text: str, limit: int) -> list[str]:
    """Break text into paragraphs, or smaller parts if one is too long."""
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= limit:
            units.append(paragraph)
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            if len(sentence) <= limit:
                units.append(sentence)
            else:
                units.extend(hard_split(sentence, limit))
    return units


def tail(text: str, size: int) -> str:
    """Return up to size characters from the end, on a word boundary."""
    if size <= 0:
        return ""
    if len(text) <= size:
        return text
    piece = text[-size:]
    if not text[-size - 1].isspace():  # we started in the middle of a word
        parts = piece.split(maxsplit=1)
        piece = parts[1] if len(parts) == 2 else ""
    return piece.strip()


def pack(units: list[str], max_chars: int, overlap: int) -> list[str]:
    """Greedily join units into chunks, carrying overlap forward."""
    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= max_chars:
            current = candidate
            continue
        chunks.append(current)
        carry = tail(current, overlap)
        current = f"{carry}\n\n{unit}" if carry else unit
    if current:
        chunks.append(current)
    return chunks


def chunk_document(
    doc: Document, max_chars: int = 1200, overlap: int = 200
) -> list[Chunk]:
    """Chunk one document. Overlap never crosses a heading."""
    if max_chars < 10 or not 0 <= overlap < max_chars // 2:
        raise ValueError("need max_chars >= 10 and 0 <= overlap < max_chars // 2")
    # Leave room for the carried overlap and the "\n\n" separator.
    unit_limit = max_chars - overlap - 2
    is_markdown = doc.source.lower().endswith(".md")
    sections = split_sections(doc.text) if is_markdown else [("", doc.text)]

    chunks: list[Chunk] = []
    for heading, body in sections:
        for text in pack(split_units(body, unit_limit), max_chars, overlap):
            index = len(chunks)
            chunk_id = f"{doc.source}#{index:04d}"
            chunks.append(Chunk(chunk_id, doc.source, index, heading, text))
    return chunks


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    """Write one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    """Read chunks written by save_chunks."""
    with path.open(encoding="utf-8") as file:
        return [Chunk(**json.loads(line)) for line in file]
````

**What each part does**

- `Chunk` is the retrieval unit. `embed_text` adds the heading path for embedding while `text` stays clean for display.
- `split_sections` tracks a stack of headings, so each body knows its full path. `flush` saves the body collected so far.
- `hard_split` handles text with no usable sentence breaks, such as logs or minified code.
- `split_units` tries paragraphs, then sentences, then words. Splitting a long code block this way loses its line breaks.
- `tail` produces the overlap without starting mid-word.
- `pack` fills each chunk until the next unit would not fit. Units are capped so overlap plus one unit always fits.
- `chunk_document` validates the sizes, chunks section by section and assigns IDs. `max_chars` limits `text`, not the added heading.
- `save_chunks` and `load_chunks` persist the result so Day 7 does not re-parse PDFs.

## Tests

Create `tests/test_ingest.py`:

```python
from docsrag.ingest import load_documents, normalize_text


def test_normalize_text():
    assert normalize_text("a  \r\n\r\n\r\n\r\nb\r\n") == "a\n\nb"


def test_load_documents_filters_and_strips_bom(tmp_path):
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8-sig")
    (tmp_path / "empty.md").write_text("  \n", encoding="utf-8")
    (tmp_path / "skip.bin").write_bytes(b"\x00")
    docs = load_documents(tmp_path)
    assert [(d.source, d.text) for d in docs] == [("a.txt", "hello")]
```

- `test_normalize_text` checks line endings, trailing spaces and blank-line collapsing.
- `test_load_documents_filters_and_strips_bom` uses pytest’s `tmp_path` to check file filtering on real files.

Create `tests/test_chunk.py`:

````python
import pytest

from docsrag.chunk import chunk_document, load_chunks, save_chunks, tail
from docsrag.ingest import Document


def test_size_limit_and_overlap():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 20 + "end." for i in range(10))
    chunks = chunk_document(Document("a.txt", text), max_chars=300, overlap=60)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    for before, after in zip(chunks, chunks[1:]):
        assert after.text.startswith(tail(before.text, 60))


def test_heading_paths():
    doc = Document("g.md", "# Guide\n\nIntro.\n\n## Install\n\nRun it.")
    assert [c.heading for c in chunk_document(doc)] == ["Guide", "Guide > Install"]


def test_hash_in_code_fence_is_not_a_heading():
    doc = Document("g.md", "# A\n\n```\n# not a heading\n```")
    assert {c.heading for c in chunk_document(doc)} == {"A"}


def test_very_long_word_is_sliced():
    chunks = chunk_document(Document("a.txt", "x" * 1000), 300, 50)
    assert all(len(c.text) <= 300 for c in chunks)
    assert sum(c.text.count("x") for c in chunks) == 1000


def test_bad_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_document(Document("a.txt", "hi"), max_chars=100, overlap=50)


def test_round_trip(tmp_path):
    chunks = chunk_document(Document("a.txt", "héllo world"))
    save_chunks(chunks, tmp_path / "c.jsonl")
    assert load_chunks(tmp_path / "c.jsonl") == chunks
````

- `test_size_limit_and_overlap` checks the two core guarantees.
- `test_heading_paths` and `test_hash_in_code_fence_is_not_a_heading` cover Markdown parsing.
- `test_very_long_word_is_sliced` checks that the fallback loses no characters.
- `test_bad_overlap_rejected` covers parameter validation.
- `test_round_trip` checks that saving and loading preserves non-ASCII text.

```powershell
uv run pytest tests/test_ingest.py tests/test_chunk.py -v
```

## Chunk report

Create `scratch/day06_chunks.py`:

```python
from pathlib import Path
from statistics import median

from docsrag.chunk import chunk_document, save_chunks
from docsrag.ingest import load_documents

chunks = []
for doc in load_documents(Path("data/docs")):
    parts = chunk_document(doc)
    print(f"{doc.source}: {len(doc.text)} chars -> {len(parts)} chunks")
    chunks.extend(parts)

if not chunks:
    raise SystemExit("No chunks: add files to data/docs")

sizes = [len(c.text) for c in chunks]
print(f"total={len(chunks)} min={min(sizes)} median={median(sizes)} max={max(sizes)}")
save_chunks(chunks, Path("data/chunks.jsonl"))

# Read some real output: the first, middle and last chunk.
for c in (chunks[0], chunks[len(chunks) // 2], chunks[-1]):
    print(f"\n--- {c.id} [{c.heading}] ---\n{c.text}")
```

This script has no functions. It chunks the corpus, prints size statistics, saves the file and shows three samples.

```powershell
uv run python scratch/day06_chunks.py
```

**Exercise:** read at least 10 chunks. Look for broken sentences, PDF headers or page numbers, broken tables and tiny fragments. Then rerun with `max_chars=500, overlap=80` and `max_chars=2000, overlap=300`, and note which reads best. Restore your choice before Day 7.

## Experiment: num\_ctx truncation

This settles your open item. The script hides a code near the start of a long prompt, then asks for it with a small and a large context. Create `scratch/day06_num_ctx.py`:

```python
import json
import os
import uuid
from urllib.error import HTTPError
from urllib.request import Request, urlopen

# Works whether OLLAMA_URL is the server root or a full /api/... URL.
BASE = os.getenv("OLLAMA_URL", "http://localhost:11434").split("/api")[0].rstrip("/")
MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")


def run(num_ctx: int) -> None:
    """Send the same long prompt with a given context size."""
    prompt = (
        f"Run {uuid.uuid4()}. The secret code is MANGO-42.\n"  # unique start avoids cache reuse
        + "The sky was grey over the harbour. " * 600
        + "\nWhat is the secret code? If you cannot see it, say UNKNOWN."
    )
    body = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"num_ctx": num_ctx, "temperature": 0, "num_predict": 30},
    }
    request = Request(
        f"{BASE}/api/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=300) as response:
            data = json.load(response)
    except HTTPError as error:
        print(num_ctx, error.code, error.read().decode())
        return
    print(num_ctx, data.get("prompt_eval_count"), repr(data["response"]))


for size in (2048, 8192):
    run(size)
```

`run` builds the long prompt, calls Ollama and prints the context size, the evaluated prompt tokens and the answer, or the HTTP error.

```powershell
ollama --version
uv run --env-file .env python scratch/day06_num_ctx.py
```

If 2048 loses the code or reports far fewer prompt tokens than 8192, the prompt was truncated. Check the Ollama server log for a truncation warning too. Record the version and both lines of output.

## Commit

```powershell
git add .gitignore pyproject.toml uv.lock src/docsrag/ingest.py src/docsrag/chunk.py tests/test_ingest.py tests/test_chunk.py scratch/day06_chunks.py scratch/day06_num_ctx.py
git commit -m 'Day 6: document ingestion and chunking'
git push
```

## Done checklist

- [ ] All new tests pass
- [ ] `data/chunks.jsonl` is created from 5 or more documents
- [ ] At least 10 chunks inspected by eye
- [ ] Chunk size and overlap chosen, with a reason
- [ ] `num_ctx` experiment run and recorded
- [ ] Committed and pushed

## Self-check questions

1. Why can a higher top-k make `num_ctx` truncation more likely, and which part of the prompt is at risk?
2. What does overlap cost in storage and in retrieved context?
3. Why embed the heading path but keep it separate from `text`?
4. When would token-based sizing be worth adding?
5. If you edit one document, which chunk IDs can change?

## Troubleshooting

| Symptom | Likely cause and fix |
| --- | --- |
| `UnicodeDecodeError` | File is not UTF-8. Windows PowerShell 5.1 redirection writes UTF-16, so re-save as UTF-8 in VS Code. |
| `ModuleNotFoundError: docsrag` | Run from the repo root with `uv run`. |
| PDF gives no text | It is probably scanned. Skip it for now. |
| PDF words run together or columns mix | Extraction limitation. Prefer a Markdown or text source. |
| Many tiny chunks | Many short headed sections. Note it and see whether it hurts retrieval on Day 7. |
