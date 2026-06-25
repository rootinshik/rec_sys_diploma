"""
Предобработка текстов товаров для генерации эмбеддингов.

Шаги:
1. Загрузка метаданных (meta_Books.json.gz) и отзывов (Books_5.json.gz)
2. Очистка текста: удаление HTML, URL, не-Unicode символов, нормализация пробелов
3. Выбор топ-3 отзывов по helpful votes для каждого товара
4. Конкатенация: "{title}. {description} Review 1: ... Review 2: ... Review 3: ..."
5. Обрезка до MAX_TOKENS токенов
6. Сохранение item_texts.parquet в data/processed/

Использование:
  ~/.local/bin/uv run python src/data/text_preprocessing.py
"""

import argparse
import gzip
import heapq
import html
import json
import logging
import re
import time
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

MAX_TOKENS = 1024
MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"

# Регулярки для очистки текста
RE_HTML_TAGS = re.compile(r"<[^>]+>")
RE_URL = re.compile(r"https?://\S+|www\.\S+")
RE_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")
RE_MULTI_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Очистка текста: HTML, URL, контрольные символы, лишние пробелы."""
    if not text:
        return ""
    text = html.unescape(text)
    text = RE_HTML_TAGS.sub(" ", text)
    text = RE_URL.sub("", text)
    text = RE_CONTROL_CHARS.sub(" ", text)
    text = RE_MULTI_SPACES.sub(" ", text)
    return text.strip()


def load_metadata(path: Path, target_asins: set[str] | None = None) -> dict[str, dict]:
    """Загрузка метаданных товаров из meta_Books.json.gz.

    Args:
        path: путь к meta_Books.json.gz
        target_asins: если задано, загружаются только товары из этого множества
    """
    log.info("Загрузка метаданных из %s ...", path.name)
    if target_asins is not None:
        log.info("Фильтрация: загружаем только %s целевых товаров", f"{len(target_asins):,}")
    t0 = time.time()
    items = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            obj = json.loads(line)
            asin = obj.get("asin", "")
            if not asin:
                continue
            if target_asins is not None and asin not in target_asins:
                continue
            title = clean_text(obj.get("title", ""))
            # description может быть списком строк
            desc_raw = obj.get("description", "")
            if isinstance(desc_raw, list):
                desc_raw = " ".join(desc_raw)
            description = clean_text(desc_raw)
            items[asin] = {"title": title, "description": description}
            if (i + 1) % 500_000 == 0:
                log.info("  обработано %s метаданных", f"{i + 1:,}")

    log.info(
        "Загружено метаданных: %s товаров за %.1f сек",
        f"{len(items):,}",
        time.time() - t0,
    )
    return items


def _scan_reviews_from_gz(
    path: Path, top_k: int, target_asins: set[str] | None
) -> dict[str, list[tuple[int, str]]]:
    """Сканирование Books_5.json.gz и отбор топ-K отзывов (min-heap)."""
    item_heaps: dict[str, list[tuple[int, str]]] = {}
    n_total = 0
    n_with_text = 0

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            n_total += 1
            obj = json.loads(line)
            asin = obj.get("asin", "")
            text = obj.get("reviewText", "")
            if not asin or not text or not text.strip():
                continue
            if target_asins is not None and asin not in target_asins:
                continue

            n_with_text += 1
            helpful_raw = obj.get("helpful", [0, 0])
            if isinstance(helpful_raw, list) and len(helpful_raw) >= 1:
                helpful_votes = int(helpful_raw[0])
            else:
                helpful_votes = 0

            heap = item_heaps.get(asin)
            if heap is None:
                item_heaps[asin] = [(helpful_votes, text)]
            elif len(heap) < top_k:
                heapq.heappush(heap, (helpful_votes, text))
            elif helpful_votes > heap[0][0]:
                heapq.heapreplace(heap, (helpful_votes, text))

            if n_total % 5_000_000 == 0:
                log.info("  обработано %s отзывов", f"{n_total:,}")

    log.info(
        "Отзывов: %s всего | %s с текстом | %s уникальных товаров",
        f"{n_total:,}",
        f"{n_with_text:,}",
        f"{len(item_heaps):,}",
    )
    return item_heaps


def _save_reviews_cache(cache_path: Path, item_heaps: dict[str, list[tuple[int, str]]]) -> None:
    """Сохранение отфильтрованных отзывов в parquet-кэш."""
    rows = []
    for asin, heap in item_heaps.items():
        for helpful_votes, text in heap:
            rows.append({"asin": asin, "helpful_votes": helpful_votes, "text": text})
    df = pd.DataFrame(rows)
    df.to_parquet(cache_path, index=False)
    log.info("Кэш отзывов сохранен: %s (%s строк)", cache_path, f"{len(df):,}")


def _load_reviews_cache(cache_path: Path, top_k: int) -> dict[str, list[tuple[int, str]]]:
    """Загрузка отзывов из parquet-кэша."""
    df = pd.read_parquet(cache_path)
    log.info("Загружено из кэша: %s (%s строк)", cache_path.name, f"{len(df):,}")
    item_heaps: dict[str, list[tuple[int, str]]] = {}
    for asin, helpful_votes, text in df.itertuples(index=False):
        heap = item_heaps.get(asin)
        if heap is None:
            item_heaps[asin] = [(helpful_votes, text)]
        elif len(heap) < top_k:
            heapq.heappush(heap, (helpful_votes, text))
        elif helpful_votes > heap[0][0]:
            heapq.heapreplace(heap, (helpful_votes, text))
    return item_heaps


def load_top_reviews(
    path: Path,
    top_k: int = 3,
    target_asins: set[str] | None = None,
    cache_dir: Path | None = None,
) -> dict[str, list[str]]:
    """
    Загрузка топ-K отзывов по helpful votes для каждого товара.

    При первом запуске сканирует Books_5.json.gz и сохраняет отфильтрованные
    отзывы в parquet-кэш (filtered_reviews.parquet). При повторных запусках
    читает из кэша, что в разы быстрее.

    Args:
        path: путь к Books_5.json.gz
        top_k: число лучших отзывов на товар
        target_asins: если задано, обрабатываются только отзывы для этих товаров
        cache_dir: директория для кэша (по умолчанию — рядом с processed данными)
    """
    log.info("Загрузка отзывов (топ-%d по helpful) ...", top_k)
    if target_asins is not None:
        log.info("Фильтрация: обрабатываем только %s целевых товаров", f"{len(target_asins):,}")
    t0 = time.time()

    # Проверяем кэш отфильтрованных отзывов
    cache_path = (cache_dir or PROCESSED_DIR) / "filtered_reviews.parquet"
    if cache_path.exists():
        log.info("Найден кэш отзывов: %s", cache_path)
        item_heaps = _load_reviews_cache(cache_path, top_k)
    else:
        log.info("Кэш не найден, сканирование полного файла %s ...", path.name)
        item_heaps = _scan_reviews_from_gz(path, top_k, target_asins)
        # Сохраняем кэш для последующих запусков
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
        _save_reviews_cache(cache_path, item_heaps)

    # Извлекаем топ-K, сортируем по убыванию helpful и очищаем тексты
    result: dict[str, list[str]] = {}
    for asin, heap in item_heaps.items():
        heap.sort(key=lambda x: x[0], reverse=True)
        cleaned = []
        for _, raw_text in heap:
            text = clean_text(raw_text)
            if text:
                cleaned.append(text)
        if cleaned:
            result[asin] = cleaned

    log.info("Топ-%d отзывов отобраны за %.1f сек", top_k, time.time() - t0)
    return result


def build_item_texts(
    item2idx: dict[str, int],
    metadata: dict[str, dict],
    reviews: dict[str, list[str]],
    tokenizer,
    max_tokens: int = MAX_TOKENS,
) -> pd.DataFrame:
    """
    Формирование текстов для каждого товара.

    Формат: "{title}. {description} Review 1: ... Review 2: ... Review 3: ..."
    Обрезка до max_tokens.
    """
    log.info("Формирование текстов для %s товаров ...", f"{len(item2idx):,}")
    t0 = time.time()

    records = []
    n_no_meta = 0
    n_no_reviews = 0

    for asin, idx in item2idx.items():
        meta = metadata.get(asin, {})
        title = meta.get("title", "")
        description = meta.get("description", "")

        if not title and not description:
            n_no_meta += 1

        # Базовый текст
        parts = []
        if title:
            parts.append(title + ".")
        if description:
            parts.append(description)

        # Отзывы
        item_reviews = reviews.get(asin, [])
        if not item_reviews:
            n_no_reviews += 1
        for i, review in enumerate(item_reviews, 1):
            parts.append(f"Review {i}: {review}")

        full_text = " ".join(parts).strip()

        # Fallback: если вообще ничего нет — используем ASIN
        if not full_text:
            full_text = f"Book {asin}"

        # Обрезка до max_tokens
        tokens = tokenizer.encode(full_text, add_special_tokens=False)
        if len(tokens) > max_tokens:
            tokens = tokens[:max_tokens]
            full_text = tokenizer.decode(tokens, skip_special_tokens=True)

        records.append({"item_id": idx, "asin": asin, "text": full_text})

    df = pd.DataFrame(records).sort_values("item_id").reset_index(drop=True)

    log.info(
        "Тексты сформированы за %.1f сек | без метаданных: %s | без отзывов: %s",
        time.time() - t0,
        f"{n_no_meta:,}",
        f"{n_no_reviews:,}",
    )
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Предобработка текстов товаров")
    parser.add_argument("--raw_dir", type=Path, default=RAW_DIR, help="Директория с сырыми данными")
    parser.add_argument(
        "--processed_dir",
        type=Path,
        default=PROCESSED_DIR,
        help="Директория с обработанными данными",
    )
    parser.add_argument(
        "--max_tokens", type=int, default=MAX_TOKENS, help="Макс. число токенов (default: 1024)"
    )
    parser.add_argument(
        "--top_reviews", type=int, default=3, help="Число отзывов на товар (default: 3)"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.time()

    # 1. Загрузка маппинга item -> idx
    item2idx_path = args.processed_dir / "item2idx.json"
    log.info("Загрузка маппинга из %s ...", item2idx_path)
    with open(item2idx_path) as f:
        item2idx: dict[str, int] = json.load(f)
    log.info("Товаров в маппинге: %s", f"{len(item2idx):,}")

    # 2. Загрузка метаданных (только для товаров из нашего датасета)
    target_asins = set(item2idx.keys())
    metadata = load_metadata(args.raw_dir / "meta_Books.json.gz", target_asins=target_asins)

    # 3. Загрузка отзывов (только для товаров из нашего датасета)
    reviews = load_top_reviews(
        args.raw_dir / "Books_5.json.gz",
        top_k=args.top_reviews,
        target_asins=target_asins,
        cache_dir=args.processed_dir,
    )
    log.info(
        "Загружено: %s метаданных | %s с отзывами",
        f"{len(metadata):,}",
        f"{len(reviews):,}",
    )

    # 5. Токенизатор для обрезки
    log.info("Загрузка токенизатора %s ...", MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    # 6. Формирование текстов
    df = build_item_texts(item2idx, metadata, reviews, tokenizer, args.max_tokens)

    # 7. Сохранение
    output_path = args.processed_dir / "item_texts.parquet"
    df.to_parquet(output_path, index=False)
    log.info("Сохранено: %s (%s строк)", output_path, f"{len(df):,}")

    # Статистика длин текстов
    text_lengths = df["text"].str.len()
    log.info(
        "Длина текстов (символов): mean=%.0f | median=%.0f | max=%d",
        text_lengths.mean(),
        text_lengths.median(),
        text_lengths.max(),
    )

    log.info("Общее время: %.1f сек", time.time() - t_start)
    log.info("Готово")


if __name__ == "__main__":
    main()
