import numpy as np

from docsrag.embed import SentenceTransformerEmbedder
from docsrag.similarity import cosine_similarity

# 1. The formula by hand on tiny 2-D vectors, with no helper functions
a = np.array([1.0, 0.0])
b = np.array([1.0, 1.0])
manual = (a * b).sum() / (np.sqrt((a * a).sum()) * np.sqrt((b * b).sum()))
print('by hand:', round(float(manual), 3), '(expected 0.707)')

# 2. Load the model and look at its limits (the first run downloads it, so it is slow)
emb = SentenceTransformerEmbedder()
print('model:', emb.model_name, '| dimensions:', emb._model.get_embedding_dimension, '| max length:', emb.max_seq_length)
print('----------------------------------------------------------')

# 3. Embed a few sentences: two about animals, one about money, two about acceleration
sentences = [
    'The cat sat on the mat.',
    'A kitten is resting on the rug.',
    'Quarterly revenue grew by ten percent.',
    'The GPU delegate speeds up inference.',
    'Hardware acceleration makes model execution faster.',
]
vectors = emb.embed(sentences)
print('shape:', vectors.shape)  # (5, 384): five texts, 384 numbers each
print('----------------------------------------------------------')
print('first 5 numbers of vector 0:', vectors[0][:5])
print('----------------------------------------------------------')
print('length of vector 0:', float(np.linalg.norm(vectors[0])))  # about 1.0 (normalized)
print('----------------------------------------------------------')


# 4. Similarity of every pair, written once per pair (i < j)
for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        score = cosine_similarity(vectors[i], vectors[j])
        print('*********************************************')
        print(f'{score:.2f}  {sentences[i][:28]!r} vs {sentences[j][:28]!r}')