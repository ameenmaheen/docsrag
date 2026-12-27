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