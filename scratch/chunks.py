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