"""SASRec Hybrid для двухэтапной рекомендательной системы.

Содержит:
- SASRecHybrid — архитектура (ID emb + proj(nomic emb))
- SASRecReranker — inference-обёртка (загрузка чекпоинта, rerank)
- save_sasrec_config — сохранение конфига рядом с чекпоинтом
"""

import json
from pathlib import Path

import torch
import torch.nn as nn

from src.models.config import (
    SASREC_BATCH_SIZE,
    SASREC_DROPOUT,
    SASREC_EMBED_DIM,
    SASREC_LR,
    SASREC_MAX_LEN,
    SASREC_N_HEADS,
    SASREC_N_LAYERS,
    SASREC_N_NEGATIVES,
    SASREC_NEG_ALPHA,
    SASREC_WEIGHT_DECAY,
)
from src.models.sasrec_common import PAD_IDX, SASRecBackbone

# ---------------------------------------------------------------------------
# Архитектура
# ---------------------------------------------------------------------------


class SASRecHybrid(SASRecBackbone):
    """SASRec Hybrid: ID embedding + замороженный nomic-эмбеддинг с проекцией.

    Комбинация: e_i = ID_emb(i) + proj(nomic_emb(i)).
    ID embedding обучаемый, nomic замороженный, проекция обучается.
    """

    def __init__(
        self,
        vocab_size: int,
        nomic_emb_matrix: torch.Tensor,
        embed_dim: int,
        max_len: int,
        n_heads: int,
        n_layers: int,
        dropout: float,
    ):
        super().__init__(embed_dim, max_len, n_heads, n_layers, dropout)
        nomic_dim = nomic_emb_matrix.shape[1]
        self.item_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.register_buffer("nomic_emb_matrix", nomic_emb_matrix)
        self.text_projection = nn.Linear(nomic_dim, embed_dim, bias=False)

    def get_item_emb(self, item_ids: torch.Tensor) -> torch.Tensor:
        id_emb = self.item_embedding(item_ids)
        # Когда item_ids содержит больше элементов чем vocab_size, выгоднее спроецировать
        # всю nomic-матрицу одним GEMM (vocab, 768→D), затем gather по item_ids.
        # Это избегает промежуточного (B, L, K, 768) тензора ~3.6 ГБ при neg_seq.
        if item_ids.numel() > self.nomic_emb_matrix.shape[0]:
            text_emb = self.text_projection(self.nomic_emb_matrix)[item_ids]
        else:
            text_emb = self.text_projection(self.nomic_emb_matrix[item_ids])
        return id_emb + text_emb

    def get_all_item_embs(self) -> torch.Tensor:
        return self.item_embedding.weight + self.text_projection(self.nomic_emb_matrix)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        item_emb = self.get_item_emb(seq)
        return self.encode(item_emb, seq)


# ---------------------------------------------------------------------------
# Утилиты сохранения
# ---------------------------------------------------------------------------


def save_sasrec_config(
    checkpoint_path: Path | str,
    vocab_size: int,
    embed_dim: int,
    max_len: int,
    n_heads: int,
    n_layers: int,
    dropout: float,
    nomic_dim: int = 768,
) -> None:
    """Сохраняет конфиг модели рядом с чекпоинтом (*.pt → *_config.json)."""
    checkpoint_path = Path(checkpoint_path)
    config_path = checkpoint_path.with_name(checkpoint_path.stem + "_config.json")
    config = {
        "vocab_size": vocab_size,
        "embed_dim": embed_dim,
        "max_len": max_len,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "dropout": dropout,
        "nomic_dim": nomic_dim,
    }
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"SASRec конфиг сохранён: {config_path}")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


class SASRecReranker:
    """SASRec Hybrid reranker для stateless инференса.

    Загружает чекпоинт и конфиг модели, rerank-ует кандидатов от ALS/Popular.
    Работает на CPU (для latency-сравнимого инференса).
    """

    def __init__(
        self,
        checkpoint_path: Path | str,
        nomic_emb_path: Path | str,
        config_path: Path | str | None = None,
        device: str = "cpu",
    ):
        checkpoint_path = Path(checkpoint_path)
        self.device = device

        # Загрузка конфига — рядом с чекпоинтом или явно указанный
        if config_path is None:
            config_path = checkpoint_path.with_name(checkpoint_path.stem + "_config.json")
        with open(config_path) as f:
            config = json.load(f)

        self.max_len = config["max_len"]
        vocab_size = config["vocab_size"]
        embed_dim = config["embed_dim"]
        nomic_dim = config.get("nomic_dim", 768)

        # Матрица nomic-эмбеддингов (замороженная)
        nomic_embs = torch.load(nomic_emb_path, weights_only=True)
        n_items = vocab_size - 1
        nomic_emb_matrix = torch.zeros(vocab_size, nomic_dim, dtype=torch.float32)
        nomic_emb_matrix[1:] = nomic_embs[:n_items]

        self.model = SASRecHybrid(
            vocab_size=vocab_size,
            nomic_emb_matrix=nomic_emb_matrix,
            embed_dim=embed_dim,
            max_len=self.max_len,
            n_heads=config["n_heads"],
            n_layers=config["n_layers"],
            dropout=config["dropout"],
        )
        self.model.load_state_dict(
            torch.load(checkpoint_path, map_location=device, weights_only=True)
        )
        self.model.eval()
        self.model.to(device)

        print(
            f"SASRecReranker загружен: vocab={vocab_size}, embed_dim={embed_dim}, device={device}"
        )

    @torch.no_grad()
    def rerank(
        self,
        user_history: list[int],
        candidate_ids: list[int],
        top_n: int = 10,
        als_scores: list[float] | None = None,
        als_weight: float = 0.0,
    ) -> list[tuple[int, float]]:
        """Ранжирует кандидатов по скору SASRec Hybrid.

        Args:
            user_history: история взаимодействий (оригинальные item_id, 0-based)
            candidate_ids: item_id кандидатов (оригинальные, 0-based, от ALS/Popular)
            top_n: количество результатов
            als_scores: ALS distance-scores в порядке candidate_ids (для blending).
                Меньше = ближе. Если None или als_weight==0 — blending выключен.
            als_weight: вес α для blending. final = α * z(-als) + (1-α) * z(sasrec).
                Default 0.0 — обратно совместимо с прежним поведением.

        Returns:
            [(item_id, score), ...] — top-N, отсортированы по убыванию score,
            item_id в оригинальном 0-based пространстве
        """
        # Конвертируем в vocab-пространство (+1 для PAD-сдвига)
        seq = [i + 1 for i in user_history][-self.max_len :]
        pad_len = self.max_len - len(seq)
        seq = [PAD_IDX] * pad_len + seq

        seq_tensor = torch.tensor([seq], dtype=torch.long, device=self.device)
        hidden = self.model(seq_tensor)
        h_last = hidden[0, -1, :]  # (embed_dim,)

        # Эмбеддинги кандидатов (с PAD-сдвигом)
        cand_vocab_ids = [i + 1 for i in candidate_ids]
        cand_tensor = torch.tensor(cand_vocab_ids, dtype=torch.long, device=self.device)
        cand_embs = self.model.get_item_emb(cand_tensor)  # (n_cand, embed_dim)
        sasrec_scores = (h_last.unsqueeze(0) * cand_embs).sum(dim=-1)  # (n_cand,)

        if als_scores is not None and als_weight > 0.0:
            # Blending: z-norm обоих score-векторов и линейная комбинация.
            # ALS возвращает squared L2 distance — инвертируем знак, чтобы
            # больше = лучше (как у sasrec dot product).
            als_t = torch.tensor(als_scores, dtype=torch.float32, device=self.device)
            assert als_t.shape == sasrec_scores.shape, (
                f"als_scores length {als_t.shape} != candidates {sasrec_scores.shape}"
            )
            als_sim = -als_t
            als_z = (als_sim - als_sim.mean()) / (als_sim.std(unbiased=False) + 1e-9)
            sasrec_z = (sasrec_scores - sasrec_scores.mean()) / (
                sasrec_scores.std(unbiased=False) + 1e-9
            )
            scores = als_weight * als_z + (1.0 - als_weight) * sasrec_z
        else:
            scores = sasrec_scores

        top_n = min(top_n, len(candidate_ids))
        top_scores, top_indices = torch.topk(scores, top_n)

        result = []
        for idx, score in zip(top_indices.tolist(), top_scores.tolist()):
            result.append((candidate_ids[idx], float(score)))
        return result

    @torch.no_grad()
    def rank_all(self, user_history: list[int], top_n: int = 10) -> list[tuple[int, float]]:
        """Ранжирует весь каталог без предварительного recall-этапа.

        Использует get_all_item_embs() — один GEMM по всему словарю,
        что эффективнее чем rerank() с полным списком кандидатов.
        """
        seq = [i + 1 for i in user_history][-self.max_len :]
        pad_len = self.max_len - len(seq)
        seq = [PAD_IDX] * pad_len + seq

        seq_tensor = torch.tensor([seq], dtype=torch.long, device=self.device)
        hidden = self.model(seq_tensor)
        h_last = hidden[0, -1, :]  # (embed_dim,)

        # vocab[0] = PAD, vocab[1..N] = items → scores для items (0-based item_id = vocab_idx - 1)
        all_embs = self.model.get_all_item_embs()  # (vocab_size, embed_dim)
        item_embs = all_embs[1:]  # (n_items, embed_dim)
        scores = (h_last.unsqueeze(0) * item_embs).sum(dim=-1)  # (n_items,)

        top_n = min(top_n, scores.shape[0])
        top_scores, top_indices = torch.topk(scores, top_n)

        return [
            (int(idx), float(score))
            for idx, score in zip(top_indices.tolist(), top_scores.tolist())
        ]


# ---------------------------------------------------------------------------
# Обучающий скрипт
# ---------------------------------------------------------------------------


def _adaptive_budget(
    max_len: int, embed_dim: int, batch_size: int, n_negatives: int
) -> tuple[int, int]:
    """Подбираем (batch_size, n_negatives) под MPS unified memory.

    Главный потребитель — neg_emb формы (B, L, K, D), float32.
    Бюджет 0.5 ГБ на forward → ~1.5-2 ГБ с backward.
    Параметры из config.py служат верхней границей.
    """
    target_bytes = 0.5 * 1024**3
    bk_max = int(target_bytes / (max_len * embed_dim * 4))

    if batch_size * n_negatives <= bk_max:
        return batch_size, n_negatives
    if 128 * n_negatives <= bk_max:
        return 128, n_negatives
    if 128 * 100 <= bk_max:
        return 128, max(100, bk_max // 128)
    return 64, max(64, bk_max // 64)


if __name__ == "__main__":
    import numpy as np
    import pandas as pd
    from torch.utils.data import DataLoader

    from src.models.sasrec_common import (
        PopularitySampledDataset,
        fast_ndcg_at_10,
        get_cosine_schedule_with_warmup,
        train_epoch_logq,
    )

    # --- Гиперпараметры (из ноутбука 07b, лучший Optuna trial) ---
    EMBED_DIM = SASREC_EMBED_DIM
    N_HEADS = SASREC_N_HEADS
    N_LAYERS = SASREC_N_LAYERS
    DROPOUT = SASREC_DROPOUT
    LR = SASREC_LR
    WEIGHT_DECAY = SASREC_WEIGHT_DECAY
    BATCH_SIZE = SASREC_BATCH_SIZE
    MAX_LEN = SASREC_MAX_LEN
    N_NEGATIVES = SASREC_N_NEGATIVES
    NEG_ALPHA = SASREC_NEG_ALPHA
    MAX_EPOCHS = 50
    PATIENCE = 10
    WARMUP_RATIO = 0.05
    NOMIC_DIM = 768
    RANDOM_SEED = 42

    PROCESSED_DIR = Path("data/processed")
    ARTIFACTS_DIR = Path("artifacts/models")
    NOMIC_EMB_PATH = Path("artifacts/item_nomic_embs.pt")
    CHECKPOINT_PATH = ARTIFACTS_DIR / "sasrec_hybrid_best.pt"

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"Устройство: {device}")

    # --- Данные ---
    print("Загрузка данных...")
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    n_items = int(max(train["item_id"].max(), val["item_id"].max(), test["item_id"].max()) + 1)
    VOCAB_SIZE = n_items + 1  # индекс 0 = PAD
    print(f"Товаров: {n_items}, vocab_size: {VOCAB_SIZE}")

    # Последовательности со сдвигом +1 (PAD=0)
    train_sorted = train.sort_values(["user_id", "timestamp"])
    user_sequences = (
        train_sorted.groupby("user_id")["item_id"]
        .apply(lambda x: (x.values + 1).tolist())
        .to_dict()
    )
    val_ground_truth = (
        val.groupby("user_id")["item_id"].apply(lambda x: set(x.values + 1)).to_dict()
    )
    print(f"Пользователей в train: {len(user_sequences)}, val: {len(val_ground_truth)}")

    # Распределение популярности для popularity-aware sampling
    pop_counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    vc = train["item_id"].value_counts()
    pop_counts[vc.index.values + 1] = vc.values
    pop_counts[PAD_IDX] = 0

    # --- Nomic эмбеддинги ---
    print("Загрузка nomic эмбеддингов...")
    nomic_embs = torch.load(NOMIC_EMB_PATH, weights_only=True)
    nomic_emb_matrix = torch.zeros(VOCAB_SIZE, NOMIC_DIM, dtype=torch.float32)
    nomic_emb_matrix[1:] = nomic_embs[:n_items]

    # --- Адаптивный budget MPS (см. _adaptive_budget) ---
    bs, n_neg = _adaptive_budget(MAX_LEN, EMBED_DIM, BATCH_SIZE, N_NEGATIVES)
    if (bs, n_neg) != (BATCH_SIZE, N_NEGATIVES):
        print(f"Адаптивный budget: batch={bs}, n_neg={n_neg} (вместо {BATCH_SIZE}/{N_NEGATIVES})")

    # --- Датасет с popularity-aware negatives ---
    dataset = PopularitySampledDataset(
        user_sequences=user_sequences,
        vocab_size=VOCAB_SIZE,
        max_len=MAX_LEN,
        n_negatives=n_neg,
        pop_counts=pop_counts,
        alpha=NEG_ALPHA,
    )
    loader = DataLoader(
        dataset,
        batch_size=bs,
        shuffle=True,
        num_workers=4,
        persistent_workers=True,
        multiprocessing_context="fork",
    )
    print(f"Батчей в эпохе: {len(loader)} (alpha={NEG_ALPHA})")

    # --- Модель ---
    model = SASRecHybrid(
        vocab_size=VOCAB_SIZE,
        nomic_emb_matrix=nomic_emb_matrix,
        embed_dim=EMBED_DIM,
        max_len=MAX_LEN,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        dropout=DROPOUT,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Параметров: {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=WEIGHT_DECAY
    )
    total_steps = MAX_EPOCHS * len(loader)
    warmup_steps = int(WARMUP_RATIO * total_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # --- Обучение с early stopping по val NDCG@10 ---
    best_ndcg = -1.0
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        loss = train_epoch_logq(model, loader, optimizer, device, scheduler, use_logq=True)
        val_ndcg = fast_ndcg_at_10(model, user_sequences, val_ground_truth, device, MAX_LEN)
        print(f"Эпоха {epoch:2d}/{MAX_EPOCHS}: loss={loss:.4f}, val_ndcg@10={val_ndcg:.4f}")

        if val_ndcg > best_ndcg:
            best_ndcg = val_ndcg
            patience_counter = 0
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print(f"  Лучшая модель сохранена (ndcg@10={best_ndcg:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping на эпохе {epoch} (patience={PATIENCE})")
                break

    print(f"Обучение завершено. Лучший val NDCG@10: {best_ndcg:.4f}")

    save_sasrec_config(
        CHECKPOINT_PATH,
        vocab_size=VOCAB_SIZE,
        embed_dim=EMBED_DIM,
        max_len=MAX_LEN,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        dropout=DROPOUT,
        nomic_dim=NOMIC_DIM,
    )
