"""Тесты SASRecReranker: загрузка чекпоинта и контракт rerank/rank_all.

Чекпоинт, конфиг и nomic-эмбеддинги строятся в tmp_path фикстурой
reranker_artifacts (см. conftest).
"""

from src.models.sasrec import SASRecReranker
from tests.conftest import N_ITEMS


def _load(reranker_artifacts):
    checkpoint_path, nomic_emb_path = reranker_artifacts
    return SASRecReranker(
        checkpoint_path=checkpoint_path,
        nomic_emb_path=nomic_emb_path,
        device="cpu",
    )


class TestRerankContract:
    def test_returns_at_most_top_n(self, reranker_artifacts):
        rr = _load(reranker_artifacts)
        candidates = [0, 1, 2, 3, 4, 5]
        result = rr.rerank(user_history=[0, 1], candidate_ids=candidates, top_n=3)
        assert len(result) == 3

    def test_top_n_clamped_to_candidates(self, reranker_artifacts):
        rr = _load(reranker_artifacts)
        candidates = [0, 1]
        result = rr.rerank(user_history=[2, 3], candidate_ids=candidates, top_n=10)
        assert len(result) == 2

    def test_scores_sorted_descending(self, reranker_artifacts):
        rr = _load(reranker_artifacts)
        result = rr.rerank(user_history=[0, 1, 2], candidate_ids=[0, 1, 2, 3, 4, 5], top_n=5)
        scores = [s for _, s in result]
        assert scores == sorted(scores, reverse=True)

    def test_items_come_from_candidates(self, reranker_artifacts):
        rr = _load(reranker_artifacts)
        candidates = [1, 3, 5, 7]
        result = rr.rerank(user_history=[0, 2], candidate_ids=candidates, top_n=4)
        assert all(item in candidates for item, _ in result)

    def test_deterministic_in_eval(self, reranker_artifacts):
        rr = _load(reranker_artifacts)
        args = dict(user_history=[0, 1, 2], candidate_ids=[0, 1, 2, 3, 4], top_n=5)
        assert rr.rerank(**args) == rr.rerank(**args)


class TestRankAll:
    def test_returns_top_n_over_full_catalog(self, reranker_artifacts):
        rr = _load(reranker_artifacts)
        result = rr.rank_all(user_history=[0, 1, 2], top_n=5)
        assert len(result) == 5
        items = [i for i, _ in result]
        assert all(0 <= i < N_ITEMS for i in items)

    def test_scores_sorted_descending(self, reranker_artifacts):
        rr = _load(reranker_artifacts)
        result = rr.rank_all(user_history=[0, 1], top_n=N_ITEMS)
        scores = [s for _, s in result]
        assert scores == sorted(scores, reverse=True)
