"""Тесты ALSRecaller: folding-in математика и recommend-контракт.

Артефакты ALS строятся в tmp_path фикстурой als_artifacts_dir (см. conftest).
"""

import numpy as np

from src.models.als import ALSRecaller


class TestFoldingIn:
    def test_returns_factor_dim_vector(self, als_artifacts_dir):
        rec = ALSRecaller(als_artifacts_dir)
        vec = rec._folding_in([0, 1, 2])
        assert vec.shape == (rec.factors,)

    def test_deterministic(self, als_artifacts_dir):
        rec = ALSRecaller(als_artifacts_dir)
        v1 = rec._folding_in([0, 1, 2, 3])
        v2 = rec._folding_in([0, 1, 2, 3])
        assert np.array_equal(v1, v2)

    def test_order_invariant(self, als_artifacts_dir):
        rec = ALSRecaller(als_artifacts_dir)
        v1 = rec._folding_in([0, 1, 2, 3])
        v2 = rec._folding_in([3, 2, 1, 0])
        assert np.allclose(v1, v2, atol=1e-6)

    def test_empty_history_gives_zero_vector(self, als_artifacts_dir):
        rec = ALSRecaller(als_artifacts_dir)
        vec = rec._folding_in([])
        assert np.allclose(vec, 0.0)

    def test_out_of_range_ids_give_zero_vector(self, als_artifacts_dir):
        rec = ALSRecaller(als_artifacts_dir)
        # Все id вне диапазона [0, n_items) → нулевой вектор
        vec = rec._folding_in([10_000, -5])
        assert np.allclose(vec, 0.0)

    def test_nonzero_vector_is_unit_norm(self, als_artifacts_dir):
        rec = ALSRecaller(als_artifacts_dir)
        vec = rec._folding_in([0, 1, 2, 3, 4])
        norm = np.linalg.norm(vec)
        # Либо нулевой (вырожденный случай), либо единичной нормы
        assert np.isclose(norm, 1.0, atol=1e-5) or np.isclose(norm, 0.0)


class TestRecommend:
    def test_returns_at_most_k(self, als_artifacts_dir):
        rec = ALSRecaller(als_artifacts_dir)
        candidates, scores = rec.recommend([0, 1, 2], k=5)
        assert len(candidates) <= 5
        assert len(candidates) == len(scores)

    def test_excludes_seen_items(self, als_artifacts_dir):
        rec = ALSRecaller(als_artifacts_dir)
        history = [0, 1, 2, 3]
        candidates, _ = rec.recommend(history, k=8)
        assert all(c not in set(history) for c in candidates)

    def test_candidate_ids_in_valid_range(self, als_artifacts_dir):
        rec = ALSRecaller(als_artifacts_dir)
        candidates, _ = rec.recommend([0, 1, 2], k=5)
        assert all(0 <= c < rec.n_items for c in candidates)
