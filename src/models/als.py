"""ALS recaller для двухэтапной рекомендательной системы.

Содержит:
- ALSRecaller — inference-обёртка (folding-in + FAISS поиск)
- build_faiss_index — построение FAISS HNSW индекса
- save_als_artifacts — нормализация факторов, YtY, FAISS, конфиг
"""

import json
from pathlib import Path

import faiss
import implicit
import numpy as np
import scipy.sparse as sp

from src.models.config import (
    ALS_ALPHA,
    ALS_FACTORS,
    ALS_ITERATIONS,
    ALS_REGULARIZATION,
)

RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Обучение
# ---------------------------------------------------------------------------


def train_als(
    train_sparse: sp.csr_matrix,
    factors: int = ALS_FACTORS,
    regularization: float = ALS_REGULARIZATION,
    alpha: float = ALS_ALPHA,
    iterations: int = ALS_ITERATIONS,
    random_state: int = RANDOM_SEED,
) -> implicit.als.AlternatingLeastSquares:
    """Обучает ALS модель на train sparse матрице.

    Параметры по умолчанию — лучшие из Optuna (val Recall@100).
    """
    model = implicit.als.AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        alpha=alpha,
        iterations=iterations,
        random_state=random_state,
        use_gpu=False,
    )
    model.fit(train_sparse)
    return model


# ---------------------------------------------------------------------------
# FAISS индекс
# ---------------------------------------------------------------------------


def build_faiss_index(
    item_factors_norm: np.ndarray,
    m: int = 32,
    ef_construction: int = 200,
    ef_search: int = 128,
) -> faiss.IndexHNSWFlat:
    """Строит FAISS HNSW индекс из L2-нормализованных item-факторов."""
    dim = item_factors_norm.shape[1]
    index = faiss.IndexHNSWFlat(dim, m)
    index.hnsw.efConstruction = ef_construction
    index.add(item_factors_norm.astype(np.float32))
    index.hnsw.efSearch = ef_search
    return index


# ---------------------------------------------------------------------------
# Сохранение артефактов
# ---------------------------------------------------------------------------


def save_als_artifacts(
    model: implicit.als.AlternatingLeastSquares,
    n_users: int,
    n_items: int,
    artifacts_dir: Path | str,
) -> None:
    """Нормализует item-факторы, строит FAISS индекс, сохраняет все артефакты.

    Артефакты:
    - als_item_factors.npy — L2-нормализованные item-факторы
    - als_YtY.npy — Y^T Y матрица (для folding-in)
    - als_faiss_index.bin — HNSW индекс
    - als_config.json — гиперпараметры и размерность
    """
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    item_factors = model.item_factors.copy()
    norms = np.linalg.norm(item_factors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    item_factors_norm = (item_factors / norms).astype(np.float32)

    # YtY в float64 для численной стабильности
    YtY = (item_factors_norm.astype(np.float64).T @ item_factors_norm.astype(np.float64)).astype(
        np.float32
    )

    index = build_faiss_index(item_factors_norm)

    config = {
        "factors": int(model.factors),
        "regularization": float(model.regularization),
        "alpha": float(model.alpha),
        "iterations": int(model.iterations),
        "n_users": n_users,
        "n_items": n_items,
    }

    np.save(artifacts_dir / "als_item_factors.npy", item_factors_norm)
    np.save(artifacts_dir / "als_YtY.npy", YtY)
    faiss.write_index(index, str(artifacts_dir / "als_faiss_index.bin"))
    with open(artifacts_dir / "als_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"ALS артефакты сохранены в {artifacts_dir}")
    print(f"  item_factors: {item_factors_norm.shape}, dtype=float32")
    print(f"  FAISS HNSW: {index.ntotal} векторов, dim={index.d}")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


class ALSRecaller:
    """ALS recaller для stateless инференса через folding-in + FAISS.

    Загружает предобученные артефакты из artifacts/models/:
    - als_item_factors.npy (L2-нормализованные)
    - als_faiss_index.bin (HNSW индекс)
    - als_config.json

    User-вектор вычисляется на лету по истории взаимодействий (folding-in).
    """

    def __init__(self, model_dir: Path | str, ef_search: int = 128):
        model_dir = Path(model_dir)

        with open(model_dir / "als_config.json") as f:
            config = json.load(f)

        self.n_items = config["n_items"]
        self.factors = config["factors"]
        self.regularization = config.get("regularization", 0.01)

        # float64 для численной стабильности при folding-in
        self.item_factors = np.load(model_dir / "als_item_factors.npy").astype(np.float64)

        self.index = faiss.read_index(str(model_dir / "als_faiss_index.bin"))
        self.index.hnsw.efSearch = ef_search

        print(f"ALSRecaller загружен: {self.n_items} items, dim={self.factors}")

    def _folding_in(self, item_ids: list[int]) -> np.ndarray:
        """Вычисляет user-вектор через folding-in (ALS update step).

        Использует только items из истории:
          u* = (Y_I^T Y_I + λI)^{-1} Y_I^T 1
        """
        valid_ids = [i for i in item_ids if 0 <= i < self.n_items]
        if not valid_ids:
            return np.zeros(self.factors, dtype=np.float32)

        Y = self.item_factors[valid_ids]

        # Убираем нулевые строки (items с нулевой нормой)
        row_norms = np.linalg.norm(Y, axis=1)
        Y = Y[row_norms > 1e-8]
        if len(Y) == 0:
            return np.zeros(self.factors, dtype=np.float32)

        YtY_local = Y.T @ Y
        A = YtY_local + self.regularization * np.eye(self.factors)
        b = Y.sum(axis=0)
        user_vec = np.linalg.solve(A, b)

        norm = np.linalg.norm(user_vec)
        if norm > 1e-8:
            user_vec = user_vec / norm

        return user_vec.astype(np.float32)

    def recommend(self, item_ids: list[int], k: int = 100) -> tuple[np.ndarray, np.ndarray]:
        """Возвращает top-K кандидатов через folding-in + FAISS.

        Args:
            item_ids: история взаимодействий (оригинальные item_id, 0-based)
            k: количество кандидатов

        Returns:
            (candidate_item_ids, scores) — item_id в 0-based пространстве
        """
        user_vec = self._folding_in(item_ids)
        seen = set(item_ids)

        n_query = min(k + len(seen) + 1, self.index.ntotal)
        distances, indices = self.index.search(user_vec.reshape(1, -1), n_query)

        candidates, scores = [], []
        for idx, dist in zip(indices[0], distances[0]):
            if idx >= 0 and idx not in seen:
                candidates.append(int(idx))
                scores.append(float(dist))
            if len(candidates) >= k:
                break

        return np.array(candidates, dtype=np.int64), np.array(scores, dtype=np.float32)


# ---------------------------------------------------------------------------
# Обучающий скрипт
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    import pandas as pd
    import scipy.sparse as sp

    PROCESSED_DIR = Path("data/processed")
    ARTIFACTS_DIR = Path("artifacts/models")

    print("Загрузка данных...")
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    n_users = int(max(train["user_id"].max(), val["user_id"].max(), test["user_id"].max()) + 1)
    n_items = int(max(train["item_id"].max(), val["item_id"].max(), test["item_id"].max()) + 1)
    print(f"Пользователей: {n_users}, товаров: {n_items}")

    train_sparse = sp.csr_matrix(
        (np.ones(len(train), dtype=np.float32), (train["user_id"].values, train["item_id"].values)),
        shape=(n_users, n_items),
    )
    print(f"Train sparse: {train_sparse.shape}, nnz={train_sparse.nnz}")

    print("Обучение ALS (лучшие параметры из Optuna, ноутбук 04)...")
    model = train_als(train_sparse)

    save_als_artifacts(model, n_users, n_items, ARTIFACTS_DIR)
