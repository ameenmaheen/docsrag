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