"""Общие компоненты для обучения и оценки SASRec моделей.

Используется ноутбуками 05-07 для устранения дублирования кода.
Все модели должны реализовать интерфейс:
  - get_item_emb(item_ids) -> Tensor
  - get_all_item_embs() -> Tensor
  - forward(seq) -> Tensor
"""

import math
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import Dataset
from tqdm.auto import tqdm

PAD_IDX = 0


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class SASRecDataset(Dataset):
    """Датасет для обучения SASRec.

    Для каждого юзера:
    - input_seq = [i1, ..., i_{n-1}], target_seq = [i2, ..., in]
    - Обрезка до последних max_len элементов, паддинг слева
    - N random negatives на каждую позицию (для CE loss / sampled softmax)
    """

    def __init__(
        self,
        user_sequences: dict[int, list[int]],
        vocab_size: int,
        max_len: int,
        n_negatives: int = 1,
    ):
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.n_negatives = n_negatives
        # Фильтруем юзеров с >= 2 items (нужна хотя бы одна пара input-target)
        self.users = []
        self.sequences = []
        self.item_sets = []
        for uid, seq in user_sequences.items():
            if len(seq) >= 2:
                self.users.append(uid)
                self.sequences.append(seq)
                self.item_sets.append(set(seq))

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        item_set = self.item_sets[idx]

        # input = все кроме последнего, target = все кроме первого
        input_ids = seq[:-1]
        target_ids = seq[1:]

        # Обрезка до последних max_len
        input_ids = input_ids[-self.max_len :]
        target_ids = target_ids[-self.max_len :]
        seq_len = len(input_ids)

        # Векторизованный negative sampling
        neg_ids = self._sample_negatives(item_set, seq_len)

        # Паддинг слева
        pad_len = self.max_len - seq_len
        input_ids = [PAD_IDX] * pad_len + input_ids
        target_ids = [PAD_IDX] * pad_len + target_ids
        if pad_len > 0:
            pad_negs = np.zeros((pad_len, self.n_negatives), dtype=np.int64)
            neg_ids = np.concatenate([pad_negs, neg_ids], axis=0)

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(target_ids, dtype=torch.long),
            torch.from_numpy(neg_ids),
        )

    def _sample_negatives(self, item_set: set, seq_len: int) -> np.ndarray:
        """Векторизованный negative sampling: для каждой позиции n_negatives случайных items."""
        total = seq_len * self.n_negatives
        # Сэмплируем с запасом для rejection
        oversampled = np.random.randint(1, self.vocab_size, size=total * 2)
        # Фильтруем items из истории юзера
        mask = np.array([x not in item_set for x in oversampled])
        valid = oversampled[mask]

        if len(valid) >= total:
            return valid[:total].reshape(seq_len, self.n_negatives)

        # Fallback: если не хватило, добираем поштучно
        result = list(valid[:total])
        while len(result) < total:
            neg = random.randint(1, self.vocab_size - 1)
            if neg not in item_set:
                result.append(neg)
        return np.array(result, dtype=np.int64).reshape(seq_len, self.n_negatives)


# ---------------------------------------------------------------------------
# LR scheduler
# ---------------------------------------------------------------------------


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    """Cosine LR schedule с linear warmup."""

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------


def ndcg_at_k(ranked_items: np.ndarray, ground_truth: set, k: int) -> float:
    """NDCG@K."""
    dcg = 0.0
    for i, item_id in enumerate(ranked_items[:k]):
        if item_id in ground_truth:
            dcg += 1.0 / np.log2(i + 2)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(k, len(ground_truth))))
    return dcg / max(idcg, 1e-10)


def hr_at_k(ranked_items: np.ndarray, ground_truth: set, k: int) -> float:
    """Hit Rate@K."""
    return 1.0 if any(item in ground_truth for item in ranked_items[:k]) else 0.0


def mrr_score(ranked_items: np.ndarray, ground_truth: set) -> float:
    """Mean Reciprocal Rank."""
    for i, item_id in enumerate(ranked_items):
        if item_id in ground_truth:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(ranked_items: np.ndarray, ground_truth: set, k: int) -> float:
    """Recall@K: доля ground truth items, попавших в top-K."""
    hits = sum(1 for item in ranked_items[:k] if item in ground_truth)
    return hits / max(len(ground_truth), 1)


# ---------------------------------------------------------------------------
# Обучение
# ---------------------------------------------------------------------------


class PopularitySampledDataset(Dataset):
    """SASRec dataset с popularity-aware negative sampling и logQ correction.

    Параметр alpha управляет смещением:
        q(item) ∝ (pop_counts[item] + smooth) ** alpha
        alpha=0 → uniform (как SASRecDataset)
        alpha=0.75 → стандарт word2vec
        alpha=1.0 → пропорционально частоте

    Возвращает (input_ids, target_ids, neg_ids, neg_log_q, pos_log_q).
    log_q используется для logQ correction в train_epoch_logq.

    Скоростные оптимизации:
    - sampling через torch.multinomial (alias-метод в C++) — быстрее np.random.choice
      на больших vocab (188K items)
    - rejection истории через np.isin вместо Python-генератора
    - истории юзера предкэшированы как numpy-массивы
    """

    def __init__(
        self,
        user_sequences: dict[int, list[int]],
        vocab_size: int,
        max_len: int,
        n_negatives: int,
        pop_counts: np.ndarray,
        alpha: float,
        smooth: float = 1.0,
    ):
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.n_negatives = n_negatives
        self.alpha = alpha

        # Вес для multinomial: PAD получает 0 → не сэмплируется
        weights = (pop_counts.astype(np.float64) + smooth) ** alpha
        weights[PAD_IDX] = 0.0
        prob = weights / weights.sum()

        with np.errstate(divide="ignore"):
            log_q = np.log(np.maximum(prob, 1e-30))
        self.log_q = log_q.astype(np.float32)

        # torch.multinomial внутренне нормализует, можно подавать сырые веса
        self.weights_torch = torch.from_numpy(weights.astype(np.float32))

        # Истории: numpy-массивы для np.isin (rejection в C, без Python-loop)
        self.users: list[int] = []
        self.sequences: list[list[int]] = []
        self.item_arrs: list[np.ndarray] = []
        for uid, seq in user_sequences.items():
            if len(seq) >= 2:
                self.users.append(uid)
                self.sequences.append(seq)
                self.item_arrs.append(np.unique(np.asarray(seq, dtype=np.int64)))

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        item_arr = self.item_arrs[idx]

        input_ids = seq[:-1][-self.max_len :]
        target_ids = seq[1:][-self.max_len :]
        seq_len = len(input_ids)

        neg_ids = self._sample_negatives(item_arr, seq_len)

        pad_len = self.max_len - seq_len
        input_ids = [PAD_IDX] * pad_len + input_ids
        target_ids = [PAD_IDX] * pad_len + target_ids
        if pad_len > 0:
            pad_negs = np.zeros((pad_len, self.n_negatives), dtype=np.int64)
            neg_ids = np.concatenate([pad_negs, neg_ids], axis=0)

        neg_log_q = self.log_q[neg_ids]
        target_arr = np.asarray(target_ids, dtype=np.int64)
        pos_log_q = self.log_q[target_arr]

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.from_numpy(target_arr),
            torch.from_numpy(neg_ids),
            torch.from_numpy(neg_log_q),
            torch.from_numpy(pos_log_q),
        )

    def _sample_negatives(self, item_arr: np.ndarray, seq_len: int) -> np.ndarray:
        """Popularity-weighted sampling через torch.multinomial + np.isin rejection."""
        total = seq_len * self.n_negatives
        oversample = total * 2
        cand = torch.multinomial(self.weights_torch, oversample, replacement=True).numpy()
        mask = ~np.isin(cand, item_arr, assume_unique=False)
        valid = cand[mask]

        if len(valid) >= total:
            return valid[:total].reshape(seq_len, self.n_negatives)

        # Добор, если оверсэмплинг не покрыл total (редко при больших item_arr)
        parts = [valid]
        collected = len(valid)
        while collected < total:
            extra = torch.multinomial(
                self.weights_torch, max(total - collected, 1024), replacement=True
            ).numpy()
            extra = extra[~np.isin(extra, item_arr, assume_unique=False)]
            parts.append(extra)
            collected += len(extra)

        return np.concatenate(parts)[:total].reshape(seq_len, self.n_negatives)


def train_epoch(model, loader, optimizer, device, scheduler=None):
    """Одна эпоха обучения. CE loss (sampled softmax) с N random negatives.

    Использует единый интерфейс: model.get_item_emb(ids) для получения эмбеддингов.
    """
    model.train()
    total_loss = 0.0
    n_batches = 0

    for input_seq, target_seq, neg_seq in loader:
        input_seq = input_seq.to(device)
        target_seq = target_seq.to(device)
        neg_seq = neg_seq.to(device)

        # Forward
        hidden = model(input_seq)  # (batch, L, dim)

        # Эмбеддинги positive и negative
        pos_emb = model.get_item_emb(target_seq)  # (batch, L, dim)
        neg_emb = model.get_item_emb(neg_seq)  # (batch, L, n_neg, dim)

        # Скоры через dot product
        pos_scores = (hidden * pos_emb).sum(dim=-1, keepdim=True)  # (batch, L, 1)
        B, L, D = hidden.shape
        N_neg = neg_emb.size(2)
        neg_scores = torch.bmm(
            hidden.reshape(B * L, 1, D),
            neg_emb.reshape(B * L, N_neg, D).transpose(1, 2),
        ).reshape(B, L, N_neg)

        # CE loss: positive = class 0
        logits = torch.cat([pos_scores, neg_scores], dim=-1)
        mask = target_seq != PAD_IDX
        labels = torch.zeros(logits.size(0), logits.size(1), dtype=torch.long, device=device)
        loss = F.cross_entropy(logits[mask], labels[mask])

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


def train_epoch_logq(model, loader, optimizer, device, scheduler=None, use_logq: bool = True):
    """Эпоха обучения с logQ correction для popularity-aware негативов.

    Использует PopularitySampledDataset — loader должен возвращать 5-tuple:
    (input_seq, target_seq, neg_seq, neg_log_q, pos_log_q).

    use_logq=False — отключает корректировку (для контрольных экспериментов).
    """
    model.train()
    total_loss = 0.0
    n_batches = 0

    for input_seq, target_seq, neg_seq, neg_log_q, pos_log_q in loader:
        input_seq = input_seq.to(device)
        target_seq = target_seq.to(device)
        neg_seq = neg_seq.to(device)
        if use_logq:
            neg_log_q = neg_log_q.to(device)
            pos_log_q = pos_log_q.to(device)

        hidden = model(input_seq)  # (B, L, D)
        pos_emb = model.get_item_emb(target_seq)  # (B, L, D)
        neg_emb = model.get_item_emb(neg_seq)  # (B, L, K, D)

        pos_scores = (hidden * pos_emb).sum(dim=-1, keepdim=True)  # (B, L, 1)
        B, L, D = hidden.shape
        K = neg_emb.size(2)
        neg_scores = torch.bmm(
            hidden.reshape(B * L, 1, D),
            neg_emb.reshape(B * L, K, D).transpose(1, 2),
        ).reshape(B, L, K)

        if use_logq:
            pos_scores = pos_scores - pos_log_q.unsqueeze(-1)
            neg_scores = neg_scores - neg_log_q

        logits = torch.cat([pos_scores, neg_scores], dim=-1)
        mask = target_seq != PAD_IDX
        labels = torch.zeros(logits.size(0), logits.size(1), dtype=torch.long, device=device)
        loss = F.cross_entropy(logits[mask], labels[mask])

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


# ---------------------------------------------------------------------------
# Валидация (быстрая, для early stopping / Optuna)
# ---------------------------------------------------------------------------


@torch.no_grad()
def fast_ndcg_at_10(
    model,
    user_sequences,
    val_ground_truth,
    device,
    max_seq_len,
    n_users=5000,
    seed=42,
):
    """Быстрая оценка NDCG@10 на подвыборке val-юзеров (full-catalog scoring)."""
    model.eval()
    all_item_emb = model.get_all_item_embs().detach()

    eval_uids = [uid for uid in val_ground_truth if uid in user_sequences]
    rng = np.random.RandomState(seed)
    if len(eval_uids) > n_users:
        eval_uids = rng.choice(eval_uids, size=n_users, replace=False).tolist()

    ndcg_values = []
    eval_batch = 64
    for start in range(0, len(eval_uids), eval_batch):
        batch_uids = eval_uids[start : start + eval_batch]
        seqs = []
        for uid in batch_uids:
            seq = user_sequences[uid][-max_seq_len:]
            pad_len = max_seq_len - len(seq)
            seq = [PAD_IDX] * pad_len + seq
            seqs.append(seq)

        seq_tensor = torch.tensor(seqs, dtype=torch.long, device=device)
        hidden = model(seq_tensor)
        h_last = hidden[:, -1, :]
        scores = h_last @ all_item_emb.T
        scores[:, PAD_IDX] = float("-inf")
        for i, uid in enumerate(batch_uids):
            scores[i, user_sequences[uid]] = float("-inf")

        _, topk_indices = torch.topk(scores, 10, dim=1)
        topk_indices = topk_indices.cpu().numpy()

        for i, uid in enumerate(batch_uids):
            gt = val_ground_truth[uid]
            ndcg_values.append(ndcg_at_k(topk_indices[i], gt, 10))

    return float(np.mean(ndcg_values))


# ---------------------------------------------------------------------------
# Полная оценка (val / test)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_full_catalog(
    model,
    user_sequences: dict[int, list[int]],
    ground_truth: dict[int, set[int]],
    rerank_k_values: list[int],
    recall_k_values: list[int],
    max_seq_len: int,
    device: str,
    vocab_size: int,
    eval_batch_size: int = 64,
) -> dict[str, float]:
    """Full-catalog scoring: скорим ВСЕ items для каждого юзера.

    Маскируем train-историю, чтобы не рекомендовать уже виденные items.
    Считаем метрики реранкера (NDCG, HR, MRR) и recall-этапа (Recall, Coverage).

    Coverage считается относительно полного каталога (vocab_size - 1, без PAD).
    """
    model.eval()
    k_max = max(rerank_k_values + recall_k_values)

    all_item_emb = model.get_all_item_embs().detach()

    user_ids = [uid for uid in ground_truth if uid in user_sequences]

    # Reranker метрики
    all_ndcg = {k: [] for k in rerank_k_values}
    all_hr = {k: [] for k in rerank_k_values}
    all_mrr = []

    # Recall метрики
    all_recall = {k: [] for k in recall_k_values}
    all_topk_items = {k: set() for k in recall_k_values}

    for batch_start in tqdm(range(0, len(user_ids), eval_batch_size), desc="Evaluation"):
        batch_uids = user_ids[batch_start : batch_start + eval_batch_size]

        seqs = []
        for uid in batch_uids:
            seq = user_sequences[uid][-max_seq_len:]
            pad_len = max_seq_len - len(seq)
            seq = [PAD_IDX] * pad_len + seq
            seqs.append(seq)

        seq_tensor = torch.tensor(seqs, dtype=torch.long, device=device)
        hidden = model(seq_tensor)
        h_last = hidden[:, -1, :]

        scores = h_last @ all_item_emb.T
        scores[:, PAD_IDX] = float("-inf")
        for i, uid in enumerate(batch_uids):
            scores[i, user_sequences[uid]] = float("-inf")

        _, topk_indices = torch.topk(scores, k_max, dim=1)
        topk_indices = topk_indices.cpu().numpy()

        for i, uid in enumerate(batch_uids):
            gt = ground_truth[uid]
            ranked = topk_indices[i]

            for k in rerank_k_values:
                all_ndcg[k].append(ndcg_at_k(ranked, gt, k))
                all_hr[k].append(hr_at_k(ranked, gt, k))
            all_mrr.append(mrr_score(ranked, gt))

            for k in recall_k_values:
                all_recall[k].append(recall_at_k(ranked, gt, k))
                all_topk_items[k].update(ranked[:k].tolist())

    # Coverage относительно полного каталога (без PAD)
    n_catalog_items = vocab_size - 1

    metrics = {}
    for k in rerank_k_values:
        metrics[f"ndcg_at_{k}"] = float(np.mean(all_ndcg[k]))
        metrics[f"hr_at_{k}"] = float(np.mean(all_hr[k]))
    metrics["mrr"] = float(np.mean(all_mrr))
    for k in recall_k_values:
        metrics[f"recall_at_{k}"] = float(np.mean(all_recall[k]))
        metrics[f"coverage_at_{k}"] = len(all_topk_items[k]) / n_catalog_items

    return metrics


# ---------------------------------------------------------------------------
# Генерация предиктов
# ---------------------------------------------------------------------------


@torch.no_grad()
def generate_predictions(
    model,
    user_sequences: dict[int, list[int]],
    target_user_ids: list[int],
    top_n: int,
    max_seq_len: int,
    device: str,
    batch_size: int = 64,
) -> pd.DataFrame:
    """Генерация top-N предиктов для указанных юзеров (full-catalog scoring).

    Возвращает DataFrame с колонками: user_id, item_id, score, rank.
    item_id в оригинальном пространстве (без PAD-сдвига).
    """
    model.eval()
    all_item_emb = model.get_all_item_embs().detach()

    n_users = len(target_user_ids)
    # Предаллоцируем numpy-массивы
    all_user_ids = np.empty(n_users * top_n, dtype=np.int64)
    all_item_ids = np.empty(n_users * top_n, dtype=np.int64)
    all_scores = np.empty(n_users * top_n, dtype=np.float32)
    all_ranks = np.tile(np.arange(1, top_n + 1, dtype=np.int32), n_users)

    write_pos = 0
    for batch_start in tqdm(range(0, n_users, batch_size), desc="Генерация предиктов"):
        batch_uids = target_user_ids[batch_start : batch_start + batch_size]
        batch_len = len(batch_uids)

        seqs = []
        for uid in batch_uids:
            seq = user_sequences[uid][-max_seq_len:]
            pad_len = max_seq_len - len(seq)
            seq = [PAD_IDX] * pad_len + seq
            seqs.append(seq)

        seq_tensor = torch.tensor(seqs, dtype=torch.long, device=device)
        hidden = model(seq_tensor)
        h_last = hidden[:, -1, :]

        scores = h_last @ all_item_emb.T
        scores[:, PAD_IDX] = float("-inf")
        for i, uid in enumerate(batch_uids):
            scores[i, user_sequences[uid]] = float("-inf")

        top_scores, top_indices = torch.topk(scores, top_n, dim=1)
        top_scores_np = top_scores.cpu().numpy()
        top_indices_np = top_indices.cpu().numpy()

        chunk = batch_len * top_n
        all_user_ids[write_pos : write_pos + chunk] = np.repeat(batch_uids, top_n)
        # Убираем сдвиг PAD: item_id - 1
        all_item_ids[write_pos : write_pos + chunk] = (top_indices_np - 1).ravel()
        all_scores[write_pos : write_pos + chunk] = top_scores_np.ravel()
        write_pos += chunk

    return pd.DataFrame(
        {
            "user_id": all_user_ids[:write_pos],
            "item_id": all_item_ids[:write_pos],
            "score": all_scores[:write_pos],
            "rank": all_ranks[:write_pos],
        }
    )


# ---------------------------------------------------------------------------
# Transformer-блок (общий для всех вариантов SASRec)
# ---------------------------------------------------------------------------


class SASRecTransformerBlock(nn.Module):
    """Один Transformer-блок с pre-norm, causal self-attention и FFN."""

    def __init__(self, embed_dim: int, n_heads: int, dropout: float):
        super().__init__()
        self.attn_norm = nn.LayerNorm(embed_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, causal_mask, padding_mask):
        # Self-attention с pre-norm
        residual = x
        x = self.attn_norm(x)
        x, _ = self.attention(
            x,
            x,
            x,
            attn_mask=causal_mask,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        x = x + residual

        # FFN с pre-norm
        residual = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = x + residual

        # Обнуляем PAD
        x = torch.where(padding_mask.unsqueeze(-1), torch.zeros_like(x), x)
        return x


class SASRecBackbone(nn.Module):
    """Базовый Transformer-энкодер для SASRec (без входного слоя эмбеддингов).

    Подклассы реализуют get_item_emb() и get_all_item_embs().
    Включает финальный LayerNorm после последнего блока (pre-norm архитектура).
    """

    def __init__(self, embed_dim: int, max_len: int, n_heads: int, n_layers: int, dropout: float):
        super().__init__()
        self.embed_dim = embed_dim
        self.pad_idx = PAD_IDX

        self.position_embedding = nn.Embedding(max_len, embed_dim)
        self.emb_dropout = nn.Dropout(dropout)
        self.emb_norm = nn.LayerNorm(embed_dim)

        self.blocks = nn.ModuleList(
            [SASRecTransformerBlock(embed_dim, n_heads, dropout) for _ in range(n_layers)]
        )
        # Финальный LayerNorm (стандарт для pre-norm архитектуры)
        self.final_norm = nn.LayerNorm(embed_dim)

    def encode(self, item_emb: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        """Прогон через Transformer.

        Args:
            item_emb: (batch, L, embed_dim) — эмбеддинги items
            seq: (batch, L) — оригинальные ID (для определения PAD-позиций)

        Returns:
            (batch, L, embed_dim)
        """
        batch_size, seq_len = seq.shape

        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=seq.device, dtype=torch.bool),
            diagonal=1,
        )
        padding_mask = seq == self.pad_idx

        positions = torch.arange(seq_len, device=seq.device).unsqueeze(0)
        x = item_emb + self.position_embedding(positions)
        x = self.emb_norm(x)
        x = self.emb_dropout(x)
        x = torch.where(padding_mask.unsqueeze(-1), torch.zeros_like(x), x)

        for block in self.blocks:
            x = block(x, causal_mask, padding_mask)

        # Финальная нормализация
        x = self.final_norm(x)
        x = torch.where(padding_mask.unsqueeze(-1), torch.zeros_like(x), x)

        return x
