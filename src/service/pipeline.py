"""Двухэтапный рекомендательный пайплайн: ALS recall → SASRec Hybrid rerank."""

from pathlib import Path

# torch должен быть импортирован до faiss (через als) — иначе segfault на MPS/macOS
import torch  # noqa: F401

from src.models.als import ALSRecaller
from src.models.sasrec import SASRecReranker

ARTIFACTS_DIR = Path("artifacts")
MODELS_DIR = ARTIFACTS_DIR / "models"
NOMIC_EMB_PATH = ARTIFACTS_DIR / "item_nomic_embs.pt"
SASREC_CHECKPOINT = MODELS_DIR / "sasrec_hybrid_best.pt"

ALS_TOP_K = 100  # кандидаты от ALS


class RecommendationPipeline:
    """ALS + SASRec Hybrid пайплайн для stateless инференса."""

    def __init__(self) -> None:
        # SASRec (torch) должен загружаться до ALS (faiss) — иначе segfault
        print("Загрузка SASRec Hybrid reranker...")
        self.reranker = SASRecReranker(
            checkpoint_path=SASREC_CHECKPOINT,
            nomic_emb_path=NOMIC_EMB_PATH,
            device="cpu",
        )

        print("Загрузка ALS recaller...")
        self.recaller = ALSRecaller(MODELS_DIR)

        self.n_items = self.recaller.n_items

    def recommend(self, item_ids: list[int], n: int = 10) -> list[tuple[int, float]]:
        """Возвращает top-N рекомендаций по истории взаимодействий.

        Args:
            item_ids: история взаимодействий (0-based item_id), неизвестные уже отфильтрованы
            n: количество рекомендаций

        Returns:
            [(item_id, score), ...] — top-N, отсортированы по убыванию score
        """
        candidate_ids, _ = self.recaller.recommend(item_ids, k=ALS_TOP_K)
        return self.reranker.rerank(item_ids, candidate_ids.tolist(), top_n=n)
