"""Тесты архитектуры SASRecHybrid / SASRecBackbone."""

import torch
import torch.nn as nn

from src.models.sasrec import SASRecHybrid
from src.models.sasrec_common import PAD_IDX
from tests.conftest import EMBED_DIM, MAX_LEN, N_HEADS, NOMIC_DIM, VOCAB_SIZE


class TestShapes:
    def test_forward_returns_per_position_hidden(self, tiny_hybrid_model):
        seq = torch.randint(1, VOCAB_SIZE, (3, MAX_LEN))
        out = tiny_hybrid_model(seq)
        assert out.shape == (3, MAX_LEN, EMBED_DIM)

    def test_embed_dim_divisible_by_heads(self):
        assert EMBED_DIM % N_HEADS == 0

    def test_get_all_item_embs_shape(self, tiny_hybrid_model):
        embs = tiny_hybrid_model.get_all_item_embs()
        assert embs.shape == (VOCAB_SIZE, EMBED_DIM)


class TestHybridComposition:
    def test_item_emb_equals_id_plus_proj_text(self, tiny_hybrid_model):
        ids = torch.tensor([1, 3, 5, 7])
        got = tiny_hybrid_model.get_item_emb(ids)

        id_emb = tiny_hybrid_model.item_embedding(ids)
        text_emb = tiny_hybrid_model.text_projection(tiny_hybrid_model.nomic_emb_matrix[ids])
        expected = id_emb + text_emb

        assert torch.allclose(got, expected, atol=1e-6)

    def test_all_item_embs_equals_weight_plus_proj(self, tiny_hybrid_model):
        got = tiny_hybrid_model.get_all_item_embs()
        expected = tiny_hybrid_model.item_embedding.weight + tiny_hybrid_model.text_projection(
            tiny_hybrid_model.nomic_emb_matrix
        )
        assert torch.allclose(got, expected, atol=1e-6)


class TestProjection:
    def test_projection_is_linear_768_to_64_no_bias(self, tiny_hybrid_model):
        proj = tiny_hybrid_model.text_projection
        assert isinstance(proj, nn.Linear)
        assert proj.bias is None
        assert proj.weight.shape == (EMBED_DIM, NOMIC_DIM)


class TestNomicFrozen:
    def test_nomic_is_buffer_not_parameter(self, tiny_hybrid_model):
        param_names = dict(tiny_hybrid_model.named_parameters())
        buffer_names = dict(tiny_hybrid_model.named_buffers())
        assert "nomic_emb_matrix" not in param_names
        assert "nomic_emb_matrix" in buffer_names

    def test_nomic_unchanged_after_optimizer_step(self, tiny_hybrid_model):
        model = tiny_hybrid_model
        model.train()
        before = model.nomic_emb_matrix.clone()

        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        seq = torch.randint(1, VOCAB_SIZE, (2, MAX_LEN))
        out = model(seq)
        loss = out.pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        assert torch.equal(model.nomic_emb_matrix, before)


class TestPadIndex:
    def test_id_embedding_padding_idx_is_zero(self, tiny_hybrid_model):
        assert tiny_hybrid_model.item_embedding.padding_idx == PAD_IDX

    def test_pad_id_embedding_is_zero_vector(self, tiny_hybrid_model):
        pad_emb = tiny_hybrid_model.item_embedding(torch.tensor([PAD_IDX]))
        assert torch.allclose(pad_emb, torch.zeros_like(pad_emb))

    def test_pad_only_sequence_is_handled(self, tiny_hybrid_model):
        # Последовательность из одних PAD не должна падать и даёт нули на выходе
        seq = torch.full((1, MAX_LEN), PAD_IDX, dtype=torch.long)
        out = tiny_hybrid_model(seq)
        assert out.shape == (1, MAX_LEN, EMBED_DIM)
        assert torch.allclose(out, torch.zeros_like(out))
        assert torch.isfinite(out).all()


class TestCausality:
    def test_changing_last_token_does_not_affect_earlier_positions(self, tiny_hybrid_model):
        # Causal self-attention: будущее не влияет на прошлое.
        # Меняем последний токен — выход на предыдущих позициях не меняется.
        base = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        changed = base.clone()
        changed[0, -1] = 9

        out_base = tiny_hybrid_model(base)
        out_changed = tiny_hybrid_model(changed)

        # Все позиции кроме последней совпадают
        assert torch.allclose(out_base[:, :-1, :], out_changed[:, :-1, :], atol=1e-5)
        # Последняя позиция — изменилась (вход другой)
        assert not torch.allclose(out_base[:, -1, :], out_changed[:, -1, :], atol=1e-5)


def test_model_constructs_without_disk(tiny_nomic):
    # Контроль: модель собирается из тензора без чтения artifacts
    model = SASRecHybrid(
        vocab_size=VOCAB_SIZE,
        nomic_emb_matrix=tiny_nomic,
        embed_dim=EMBED_DIM,
        max_len=MAX_LEN,
        n_heads=N_HEADS,
        n_layers=1,
        dropout=0.0,
    )
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) > 0
