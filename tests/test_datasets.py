"""Тесты датасетов SASRecDataset и PopularitySampledDataset."""

import numpy as np
import torch

from src.models.sasrec_common import PAD_IDX, PopularitySampledDataset, SASRecDataset
from tests.conftest import MAX_LEN, VOCAB_SIZE


class TestSASRecDataset:
    def test_filters_short_users(self, tiny_user_sequences):
        # Юзер 4 с историей длины 1 должен быть отброшен
        ds = SASRecDataset(
            tiny_user_sequences, vocab_size=VOCAB_SIZE, max_len=MAX_LEN, n_negatives=3
        )
        assert len(ds) == 4
        assert 4 not in ds.users

    def test_shapes_and_left_padding(self, tiny_user_sequences):
        ds = SASRecDataset(
            tiny_user_sequences, vocab_size=VOCAB_SIZE, max_len=MAX_LEN, n_negatives=3
        )
        input_ids, target_ids, neg_ids = ds[0]
        assert input_ids.shape == (MAX_LEN,)
        assert target_ids.shape == (MAX_LEN,)
        assert neg_ids.shape == (MAX_LEN, 3)
        # Левый паддинг: ведущие позиции — PAD
        n_pad = (input_ids == PAD_IDX).sum().item()
        assert input_ids[0].item() == PAD_IDX or n_pad == 0
        # PAD сосредоточен слева (нет PAD после первого не-PAD)
        first_real = (input_ids != PAD_IDX).nonzero()[0].item()
        assert (input_ids[first_real:] != PAD_IDX).all()

    def test_negatives_not_in_user_history(self, tiny_user_sequences):
        ds = SASRecDataset(
            tiny_user_sequences, vocab_size=VOCAB_SIZE, max_len=MAX_LEN, n_negatives=5
        )
        idx = ds.users.index(0)
        history = set(tiny_user_sequences[0])
        _, _, neg_ids = ds[idx]
        # Негативы на не-PAD позициях не пересекаются с историей юзера
        flat = neg_ids[neg_ids != PAD_IDX].tolist()
        assert all(n not in history for n in flat)


class TestPopularitySampledDataset:
    def _make(self, sequences, pop_counts, alpha=0.5):
        return PopularitySampledDataset(
            user_sequences=sequences,
            vocab_size=VOCAB_SIZE,
            max_len=MAX_LEN,
            n_negatives=4,
            pop_counts=pop_counts,
            alpha=alpha,
        )

    def test_returns_five_tuple_with_shapes(self, tiny_user_sequences, pop_counts):
        ds = self._make(tiny_user_sequences, pop_counts)
        item = ds[0]
        assert len(item) == 5
        input_ids, target_ids, neg_ids, neg_log_q, pos_log_q = item
        assert input_ids.shape == (MAX_LEN,)
        assert target_ids.shape == (MAX_LEN,)
        assert neg_ids.shape == (MAX_LEN, 4)
        assert neg_log_q.shape == (MAX_LEN, 4)
        assert pos_log_q.shape == (MAX_LEN,)

    def test_pad_has_zero_sampling_weight(self, tiny_user_sequences, pop_counts):
        ds = self._make(tiny_user_sequences, pop_counts)
        # PAD никогда не должен сэмплироваться как негатив
        assert ds.weights_torch[PAD_IDX].item() == 0.0

    def test_negatives_not_in_history(self, tiny_user_sequences, pop_counts):
        ds = self._make(tiny_user_sequences, pop_counts)
        idx = ds.users.index(0)
        history = set(tiny_user_sequences[0])
        _, _, neg_ids, _, _ = ds[idx]
        flat = neg_ids[neg_ids != PAD_IDX].tolist()
        assert all(n not in history for n in flat)

    def test_log_q_finite_on_sampled_negatives(self, tiny_user_sequences, pop_counts):
        ds = self._make(tiny_user_sequences, pop_counts)
        _, _, _, neg_log_q, _ = ds[0]
        assert torch.isfinite(neg_log_q).all()

    def test_alpha_zero_is_near_uniform(self, tiny_user_sequences):
        # alpha=0 → веса ~равные для всех не-PAD items
        pop = np.arange(VOCAB_SIZE, dtype=np.int64)
        pop[0] = 0
        ds = self._make(tiny_user_sequences, pop, alpha=0.0)
        non_pad_weights = ds.weights_torch[1:]
        assert torch.allclose(non_pad_weights, non_pad_weights[0].expand_as(non_pad_weights))
