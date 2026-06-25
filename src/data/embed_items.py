"""
Генерация текстовых эмбеддингов товаров через nomic-ai/nomic-embed-text-v1.5.

Шаги:
1. Загрузка предобработанных текстов из item_texts.parquet
2. Кодирование батчами через sentence-transformers
3. Сохранение тензора [n_items, 768] в artifacts/item_nomic_embs.pt
4. Логирование размерности и кол-ва эмбеддингов

Использование:
  ~/.local/bin/uv run python src/data/embed_items.py
  ~/.local/bin/uv run python src/data/embed_items.py --batch_size 64 --device mps
"""

import argparse
import logging
import time
from pathlib import Path

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")
ARTIFACTS_DIR = Path("artifacts")

MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"
EMB_DIM = 768


def load_texts(path: Path) -> pd.DataFrame:
    """Загрузка предобработанных текстов."""
    log.info("Загрузка текстов из %s ...", path.name)
    df = pd.read_parquet(path)
    log.info("Загружено: %s товаров", f"{len(df):,}")
    return df


def encode_texts(
    texts: list[str],
    model: SentenceTransformer,
    batch_size: int = 8,
    device: str = "mps",
) -> torch.Tensor:
    """
    Кодирование текстов в эмбеддинги чанками с очисткой MPS-кеша.

    nomic-embed-text-v1.5 требует префикс 'search_document: ' для документов.
    Между чанками чистим MPS-кеш, чтобы не копить фрагментированную память.
    """
    from tqdm import tqdm

    log.info(
        "Кодирование %s текстов (batch_size=%d, device=%s) ...",
        f"{len(texts):,}",
        batch_size,
        device,
    )
    t0 = time.time()

    # nomic требует префикс для типа задачи
    prefixed = [f"search_document: {t}" for t in texts]

    chunk_size = 2000
    all_embs = []
    is_mps = device == "mps"

    for start in tqdm(range(0, len(prefixed), chunk_size), desc="Чанки"):
        chunk = prefixed[start : start + chunk_size]
        emb = model.encode(
            chunk,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            device=device,
            normalize_embeddings=True,
        )
        all_embs.append(torch.from_numpy(emb))
        if is_mps:
            torch.mps.empty_cache()

    embeddings = torch.cat(all_embs, dim=0).float()

    elapsed = time.time() - t0
    log.info(
        "Кодирование завершено за %.1f сек (%.1f текстов/сек)",
        elapsed,
        len(texts) / elapsed,
    )
    log.info("Размер тензора: %s", list(embeddings.shape))
    return embeddings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Генерация текстовых эмбеддингов товаров")
    parser.add_argument(
        "--input_path",
        type=Path,
        default=PROCESSED_DIR / "item_texts.parquet",
        help="Путь к item_texts.parquet",
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        default=ARTIFACTS_DIR / "item_nomic_embs.pt",
        help="Путь для сохранения эмбеддингов",
    )
    parser.add_argument("--batch_size", type=int, default=8, help="Размер батча (default: 8)")
    parser.add_argument(
        "--device", type=str, default=None, help="Устройство: cpu, mps, cuda (default: auto)"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # автовыбор устройства
    if args.device is None:
        if torch.backends.mps.is_available():
            args.device = "mps"
        elif torch.cuda.is_available():
            args.device = "cuda"
        else:
            args.device = "cpu"
    log.info("Устройство: %s", args.device)

    # 1. Загрузка текстов
    df = load_texts(args.input_path)

    # Проверяем порядок по item_id
    assert df["item_id"].is_monotonic_increasing, "item_id должен быть отсортирован"

    # 2. Загрузка модели
    log.info("Загрузка модели %s ...", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)

    # 3. Кодирование
    texts = df["text"].tolist()
    embeddings = encode_texts(texts, model, args.batch_size, args.device)

    assert embeddings.shape == (len(df), EMB_DIM), (
        f"Ожидался размер ({len(df)}, {EMB_DIM}), получен {embeddings.shape}"
    )

    # 4. Сохранение
    log.info("Сохранение эмбеддингов в %s ...", args.output_path)
    torch.save(embeddings, args.output_path)
    size_mb = args.output_path.stat().st_size / 1e6
    log.info("Размер файла: %.1f МБ", size_mb)

    log.info("Общее время: %.1f сек", time.time() - t_start)
    log.info("Готово")


if __name__ == "__main__":
    main()
