"""Тесты метрик ранжирования из sasrec_common.py."""

import numpy as np

from src.models.sasrec_common import hr_at_k, mrr_score, ndcg_at_k, recall_at_k


class TestNDCG:
    def test_perfect_ranking_is_one(self):
        # Единственный релевантный item на первой позиции → NDCG=1.0
        ranked = np.array([5, 1, 2, 3])
        assert ndcg_at_k(ranked, {5}, k=4) == 1.0

    def test_relevant_at_second_position(self):
        # Попадание на 2-й позиции: DCG = 1/log2(3), IDCG = 1/log2(2) = 1
        ranked = np.array([1, 5, 2, 3])
        expected = (1.0 / np.log2(3)) / 1.0
        assert ndcg_at_k(ranked, {5}, k=4) == expected

    def test_miss_is_zero(self):
        ranked = np.array([1, 2, 3, 4])
        assert ndcg_at_k(ranked, {99}, k=4) == 0.0

    def test_truncation_at_k(self):
        # Релевантный item за пределами k не учитывается
        ranked = np.array([1, 2, 3, 5])
        assert ndcg_at_k(ranked, {5}, k=2) == 0.0

    def test_bounded_between_zero_and_one(self):
        ranked = np.array([1, 5, 7, 2, 9])
        val = ndcg_at_k(ranked, {5, 7}, k=5)
        assert 0.0 <= val <= 1.0


class TestHitRate:
    def test_hit_in_top_k(self):
        ranked = np.array([1, 2, 5, 3])
        assert hr_at_k(ranked, {5}, k=4) == 1.0

    def test_miss_outside_top_k(self):
        ranked = np.array([1, 2, 3, 5])
        assert hr_at_k(ranked, {5}, k=3) == 0.0

    def test_hit_exactly_at_boundary(self):
        # item на позиции k (индекс k-1) должен засчитываться
        ranked = np.array([1, 2, 5])
        assert hr_at_k(ranked, {5}, k=3) == 1.0

    def test_no_relevant_returns_zero(self):
        ranked = np.array([1, 2, 3])
        assert hr_at_k(ranked, set(), k=3) == 0.0


class TestReciprocalRank:
    def test_first_position(self):
        ranked = np.array([5, 1, 2])
        assert mrr_score(ranked, {5}) == 1.0

    def test_third_position(self):
        ranked = np.array([1, 2, 5])
        assert mrr_score(ranked, {5}) == 1.0 / 3.0

    def test_not_found(self):
        ranked = np.array([1, 2, 3])
        assert mrr_score(ranked, {99}) == 0.0


class TestRecall:
    def test_all_found(self):
        ranked = np.array([5, 7, 1, 2])
        assert recall_at_k(ranked, {5, 7}, k=4) == 1.0

    def test_half_found(self):
        ranked = np.array([5, 1, 2, 3])
        assert recall_at_k(ranked, {5, 7}, k=4) == 0.5

    def test_truncation_excludes_late_hits(self):
        ranked = np.array([1, 2, 5, 7])
        assert recall_at_k(ranked, {5, 7}, k=2) == 0.0

    def test_empty_ground_truth_is_safe(self):
        # Деление на max(len, 1) защищает от ZeroDivision
        ranked = np.array([1, 2, 3])
        assert recall_at_k(ranked, set(), k=3) == 0.0
