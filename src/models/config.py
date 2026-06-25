"""Лучшие гиперпараметры моделей."""

# ---------------------------------------------------------------------------
# ALS — ноутбук 04, trial #52, val Recall@100 = 0.1131
# ---------------------------------------------------------------------------

ALS_FACTORS = 480
ALS_REGULARIZATION = 0.038314369870636
ALS_ALPHA = 174.28611863267642
ALS_ITERATIONS = 28

# ---------------------------------------------------------------------------
# SASRec Hybrid Fixed — ноутбук 07b, MLflow run sasrec_hybrid_fixed
# val NDCG@10=0.0257, test NDCG@10=0.0119 (+13% vs 07-я модель)
# Главный фикс: popularity-aware negative sampling + logQ correction
# ---------------------------------------------------------------------------

SASREC_EMBED_DIM = 64  # n_heads=4 × embed_dim_per_head=16
SASREC_N_HEADS = 4
SASREC_N_LAYERS = 3
SASREC_DROPOUT = 0.1380249133000822
SASREC_LR = 0.0018705954109744206
SASREC_WEIGHT_DECAY = 0.01
SASREC_BATCH_SIZE = 128  # уменьшен с 256 под адаптивный budget MPS
SASREC_MAX_LEN = 50
SASREC_N_NEGATIVES = 200
SASREC_NEG_ALPHA = 0.5  # popularity-skew sampling: q ∝ (pop+1)^0.5
