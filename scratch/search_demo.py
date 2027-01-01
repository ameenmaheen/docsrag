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