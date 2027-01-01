import json
from pathlib import Path

from docsrag.chunk import load_chunks
from docsrag.embed import SentenceTransformerEmbedder
from docsrag.retrieve import VectorIndex

emb = SentenceTransformerEmbedder()


def embed(texts: list[str]) -> list[list[float]]:
    """Adapt the Day 5 embedder: NumPy array to plain lists for JSON."""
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