"""Общие фикстуры для тестов ядра моделей.

Все фикстуры синтетические: ни реальные чекпоинты, ни данные из artifacts/data
не требуются (они в .gitignore и недоступны в CI).
"""

import json

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from src.models.als import save_als_artifacts, train_als
from src.models.sasrec import SASRecHybrid, save_sasrec_config

# Параметры мини-модели (общие для всех тестов SASRec)
VOCAB_SIZE = 11  # 10 items + PAD
N_ITEMS = VOCAB_SIZE - 1
EMBED_DIM = 64
N_HEADS = 4
N_LAYERS = 2
MAX_LEN = 8
DROPOUT = 0.0  # детерминизм в eval и так, но 0.0 надёжнее
NOMIC_DIM = 768
SEED = 42


@pytest.fixture
def tiny_nomic() -> torch.Tensor:
    """Матрица nomic-эмбеддингов формы (vocab_size, nomic_dim).

    Индекс 0 (PAD) — нулевой вектор, как в боевом коде (nomic_emb_matrix[1:] = ...).
    """
    gen = torch.Generator().manual_seed(SEED)
    matrix = torch.zeros(VOCAB_SIZE, NOMIC_DIM, dtype=torch.float32)
    matrix[1:] = torch.randn(N_ITEMS, NOMIC_DIM, generator=gen)
    return matrix


@pytest.fixture
def tiny_hybrid_model(tiny_nomic: torch.Tensor) -> SASRecHybrid:
    """Готовая мини-модель SASRecHybrid в eval-режиме."""
    torch.manual_seed(SEED)
    model = SASRecHybrid(
        vocab_size=VOCAB_SIZE,
        nomic_emb_matrix=tiny_nomic,
        embed_dim=EMBED_DIM,
        max_len=MAX_LEN,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        dropout=DROPOUT,
    )
    model.eval()
    return model


@pytest.fixture
def tiny_user_sequences() -> dict[int, list[int]]:
    """Синтетические истории взаимодействий (item_id в vocab-пространстве, со сдвигом +1).

    Включает юзера с len<2 — он должен отфильтровываться датасетами.
    """
    return {
        0: [1, 2, 3, 4, 5, 6],
        1: [2, 4, 6, 8, 10],
        2: [1, 3, 5, 7, 9, 2, 4],
        3: [5, 6],
        4: [9],  # len<2 — должен быть отброшен
    }


@pytest.fixture
def pop_counts() -> np.ndarray:
    """Счётчики популярности по vocab (PAD=0)."""
    counts = np.arange(VOCAB_SIZE, dtype=np.int64)
    counts[0] = 0
    return counts


@pytest.fixture
def als_artifacts_dir(tmp_path):
    """Каталог с ALS-артефактами, обученными на синтетической матрице.

    Возвращает путь, готовый для ALSRecaller(model_dir).
    """
    rng = np.random.RandomState(SEED)
    n_users, n_items = 60, N_ITEMS
    # Плотная случайная матрица взаимодействий (implicit feedback), ~50% заполнения
    dense = (rng.rand(n_users, n_items) < 0.5).astype(np.float32)
    # Гарантируем, что каждый item и каждый юзер имеют хотя бы одно взаимодействие
    dense[np.arange(n_users), rng.randint(0, n_items, n_users)] = 1.0
    dense[rng.randint(0, n_users, n_items), np.arange(n_items)] = 1.0
    train_sparse = sp.csr_matrix(dense)

    # Повышенная регуляризация стабилизирует факторы на крошечных синтетических данных
    model = train_als(train_sparse, factors=8, regularization=0.5, iterations=5, random_state=SEED)
    save_als_artifacts(model, n_users=n_users, n_items=n_items, artifacts_dir=tmp_path)
    return tmp_path


@pytest.fixture
def reranker_artifacts(tmp_path, tiny_hybrid_model, tiny_nomic):
    """Сохраняет чекпоинт мини-модели, конфиг и nomic-эмбеддинги на диск.

    Возвращает (checkpoint_path, nomic_emb_path) для SASRecReranker.
    nomic_emb_path хранит эмбеддинги БЕЗ PAD-строки (как боевой item_nomic_embs.pt):
    форма (n_items, nomic_dim) — reranker сам добавляет нулевую PAD-строку.
    """
    checkpoint_path = tmp_path / "sasrec_hybrid_best.pt"
    nomic_emb_path = tmp_path / "item_nomic_embs.pt"

    torch.save(tiny_hybrid_model.state_dict(), checkpoint_path)
    # Боевой формат: эмбеддинги items без PAD (n_items, dim)
    torch.save(tiny_nomic[1:].clone(), nomic_emb_path)
    save_sasrec_config(
        checkpoint_path,
        vocab_size=VOCAB_SIZE,
        embed_dim=EMBED_DIM,
        max_len=MAX_LEN,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        dropout=DROPOUT,
        nomic_dim=NOMIC_DIM,
    )

    # Конфиг сохраняется как <stem>_config.json — проверим, что он на месте
    config_path = checkpoint_path.with_name(checkpoint_path.stem + "_config.json")
    assert config_path.exists()
    with open(config_path) as f:
        json.load(f)

    return checkpoint_path, nomic_emb_path
