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