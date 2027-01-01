import numpy as np
import pytest

from docsrag.similarity import cosine_scores, cosine_similarity, top_k


def test_identical_vectors_score_one():
    assert cosine_similarity([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_orthogonal_vectors_score_zero():
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)


def test_opposite_vectors_score_minus_one():
    assert cosine_similarity([1, 2], [-1, -2]) == pytest.approx(-1.0)


def test_length_does_not_matter():
    # only the direction counts: scaling a vector must not change the score
    assert cosine_similarity([1, 2], [5, 10]) == pytest.approx(1.0)


def test_zero_vector_scores_zero():
    assert cosine_similarity([0, 0], [1, 2]) == 0.0


def test_cosine_scores_match_one_by_one():
    rng = np.random.default_rng(0)  # fixed seed, so the numbers are the same every run
    docs = rng.normal(size=(6, 8)).astype(np.float32)
    query = rng.normal(size=8).astype(np.float32)
    scores = cosine_scores(query, docs)
    for i in range(6):
        assert scores[i] == pytest.approx(cosine_similarity(query, docs[i]), abs=1e-5)


def test_top_k_is_sorted_highest_first():
    result = top_k([0.1, 0.9, 0.5, 0.7], k=3)
    assert [i for i, _ in result] == [1, 3, 2]
    assert result[0][1] == pytest.approx(0.9)


def test_top_k_larger_than_the_list_returns_everything():
    assert len(top_k([0.2, 0.4], k=10)) == 2


class KeywordEmbedder:
    # A fake Embedder: dimension i counts how often keyword i appears in the text.
    KEYWORDS = ['gpu', 'quantization', 'battery']

    def embed(self, texts):
        rows = [[t.lower().count(k) for k in self.KEYWORDS] for t in texts]
        return np.array(rows, dtype=np.float32)


def test_search_finds_the_matching_document_with_a_fake_embedder():
    emb = KeywordEmbedder()
    docs = ['gpu delegate and gpu memory', 'int8 quantization basics', 'battery saving tips']
    matrix = emb.embed(docs)
    query_vec = emb.embed(['quantization'])[0]
    best_index, _ = top_k(cosine_scores(query_vec, matrix), k=1)[0]
    assert best_index == 1