from docsrag.ingest import load_documents, normalize_text


def test_normalize_text():
    assert normalize_text("a  \r\n\r\n\r\n\r\nb\r\n") == "a\n\nb"


def test_load_documents_filters_and_strips_bom(tmp_path):
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8-sig")
    (tmp_path / "empty.md").write_text("  \n", encoding="utf-8")
    (tmp_path / "skip.bin").write_bytes(b"\x00")
    docs = load_documents(tmp_path)
    assert [(d.source, d.text) for d in docs] == [("a.txt", "hello")]