from pathlib import Path

from docsrag.chunk import chunk_document, save_chunks
from docsrag.ingest import load_documents

chunks = []
for doc in load_documents(Path("data/docs")):
    # MiniLM reads about 256 word pieces, so keep chunks small.
    chunks.extend(chunk_document(doc, max_chars=800, overlap=120))

save_chunks(chunks, Path("data/chunks.jsonl"))
print(f"saved {len(chunks)} chunks")