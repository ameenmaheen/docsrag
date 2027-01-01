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