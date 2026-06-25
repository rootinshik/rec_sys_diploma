"""
Фильтрация и сэмплирование датасета Amazon Books.

Шаги:
1. Загрузка сырых оценок из Books_5.json.gz (через parquet-кэш)
2. 10-core фильтрация (итеративно: >= 10 взаимодействий у пользователя И товара)
3. Стратифицированная выборка ~150K пользователей (три страты по активности, равные доли)
4. Повторный 5-core (убрать товары, потерявшие покрытие после выборки)
5. Переиндексация в 0-based int
6. Сохранение в data/processed/ + логирование статистик

Использование:
  ~/.local/bin/uv run python src/data/filter.py
  ~/.local/bin/uv run python src/data/filter.py --subset_users 150000 --seed 42
"""

import argparse
import gzip
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


# ---------------------------------------------------------------------------
# Загрузка сырых данных
# ---------------------------------------------------------------------------


def _decompress_gzip(path: Path) -> Path:
    """Распаковывает .gz файл рядом с оригиналом, если ещё не распакован."""
    json_path = path.with_suffix("")
    if not json_path.exists():
        log.info("Распаковка %s ...", path.name)
        with gzip.open(path, "rb") as f_in, open(json_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out, length=64 * 1024 * 1024)
        log.info("Распаковано: %.2f ГБ", json_path.stat().st_size / 1e9)
    return json_path


def _normalize_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """Нормализует чанк оценок: переименование колонок, приведение типов."""
    chunk = chunk.rename(
        columns={
            "reviewerID": "user",
            "asin": "item",
            "overall": "rating",
            "unixReviewTime": "timestamp",
        }
    )
    chunk["rating"] = pd.to_numeric(chunk["rating"], errors="coerce")
    chunk["timestamp"] = (
        pd.to_numeric(chunk["timestamp"], errors="coerce").fillna(0).astype("int64")
    )
    for col in ("user", "item"):
        chunk[col] = chunk[col].fillna("").astype(str)
    return chunk[["user", "item", "rating", "timestamp"]]


def load_interactions(path: Path) -> pd.DataFrame:
    """Загрузка взаимодействий из JSON.gz с кэшированием в parquet."""
    cache = PROCESSED_DIR / "raw_interactions.parquet"
    if cache.exists():
        log.info("Загрузка из кэша %s ...", cache.name)
        t0 = time.time()
        df = pd.read_parquet(cache)
        log.info("Загружено: %s строк за %.1f сек", f"{len(df):,}", time.time() - t0)
        return df

    log.info("Загрузка из %s ...", path.name)
    t0 = time.time()

    json_path = _decompress_gzip(path)

    log.info("Парсинг JSON чанками ...")
    chunks = []
    n_rows = 0
    with pd.read_json(
        json_path, lines=True, chunksize=250_000, dtype=False, dtype_backend="pyarrow"
    ) as reader:
        for i, chunk in enumerate(reader):
            chunks.append(_normalize_chunk(chunk))
            n_rows += len(chunk)
            if (i + 1) % 10 == 0:
                log.info("Чанк %d: %s строк", i + 1, f"{n_rows:,}")

    df = pd.concat(chunks, ignore_index=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    log.info(
        "Загружено: %s строк | %s пользователей | %s товаров | %.1f сек",
        f"{len(df):,}",
        f"{df['user'].nunique():,}",
        f"{df['item'].nunique():,}",
        time.time() - t0,
    )
    return df


# ---------------------------------------------------------------------------
# Фильтрация
# ---------------------------------------------------------------------------


def apply_kcore_filter(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Итеративно удаляет пользователей и товары с менее чем k взаимодействиями."""
    log.info("Применение %d-core фильтра ...", k)
    iteration = 0
    while True:
        iteration += 1
        n_before = len(df)

        item_counts = df["item"].value_counts()
        df = df[df["item"].isin(item_counts[item_counts >= k].index)]

        user_counts = df["user"].value_counts()
        df = df[df["user"].isin(user_counts[user_counts >= k].index)]

        n_after = len(df)
        removed = n_before - n_after
        log.info(
            "Итерация %d: %s -> %s (-%s)",
            iteration,
            f"{n_before:,}",
            f"{n_after:,}",
            f"{removed:,}",
        )
        if removed == 0:
            break

    log.info(
        "После %d-core: %s пользователей | %s товаров | %s взаимодействий",
        k,
        f"{df['user'].nunique():,}",
        f"{df['item'].nunique():,}",
        f"{len(df):,}",
    )
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Стратифицированная выборка
# ---------------------------------------------------------------------------


def subsample_users(df: pd.DataFrame, n_users: int, seed: int) -> pd.DataFrame:
    """
    Стратифицированная выборка пользователей по активности.

    Три страты (low / mid / high) по числу взаимодействий,
    границы — 33-й и 66-й перцентили. Из каждой страты берётся
    равное число пользователей (n_users / 3).
    """
    user_counts = df["user"].value_counts()
    total_users = len(user_counts)
    log.info("Субсэмплинг: %s -> %s пользователей ...", f"{total_users:,}", f"{n_users:,}")

    if n_users >= total_users:
        log.info("Запрошено >= текущего числа пользователей, пропуск")
        return df

    q33 = user_counts.quantile(0.33)
    q66 = user_counts.quantile(0.66)

    low_users = user_counts[user_counts <= q33].index.tolist()
    mid_users = user_counts[(user_counts > q33) & (user_counts <= q66)].index.tolist()
    high_users = user_counts[user_counts > q66].index.tolist()

    log.info(
        "Страты: low=%s (<=%.0f) | mid=%s | high=%s (>%.0f)",
        f"{len(low_users):,}",
        q33,
        f"{len(mid_users):,}",
        f"{len(high_users):,}",
        q66,
    )

    # равное число из каждой страты
    per_stratum = n_users // 3
    rng = np.random.default_rng(seed)

    sampled = (
        rng.choice(low_users, size=min(per_stratum, len(low_users)), replace=False).tolist()
        + rng.choice(mid_users, size=min(per_stratum, len(mid_users)), replace=False).tolist()
        + rng.choice(high_users, size=min(per_stratum, len(high_users)), replace=False).tolist()
    )

    df = df[df["user"].isin(set(sampled))].reset_index(drop=True)
    log.info(
        "После выборки: %s пользователей | %s взаимодействий",
        f"{df['user'].nunique():,}",
        f"{len(df):,}",
    )
    return df


# ---------------------------------------------------------------------------
# Переиндексация
# ---------------------------------------------------------------------------


def reindex(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    """Создает 0-based целочисленные индексы для пользователей и товаров."""
    log.info("Переиндексация ...")
    users = np.sort(df["user"].unique())
    items = np.sort(df["item"].unique())
    user2idx = {u: int(i) for i, u in enumerate(users)}
    item2idx = {it: int(i) for i, it in enumerate(items)}

    df = df.copy()
    df["user_id"] = df["user"].map(user2idx)
    df["item_id"] = df["item"].map(item2idx)

    log.info(
        "Переиндексировано: %s пользователей | %s товаров",
        f"{len(user2idx):,}",
        f"{len(item2idx):,}",
    )
    return df, user2idx, item2idx


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Фильтрация и сэмплирование Amazon Books")
    parser.add_argument("--k", type=int, default=10, help="Порог первичного k-core (default: 10)")
    parser.add_argument(
        "--subset_users",
        type=int,
        default=150_000,
        help="Число пользователей для подвыборки (default: 150000)",
    )
    parser.add_argument(
        "--subset_k",
        type=int,
        default=5,
        help="k-core после субсэмплинга (default: 5)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=PROCESSED_DIR,
        help="Директория для результатов (default: data/processed)",
    )
    return parser.parse_args()


def _log_step_stats(label: str, df: pd.DataFrame) -> dict:
    """Логирует и возвращает статистику шага."""
    n_users = df["user"].nunique()
    n_items = df["item"].nunique()
    n_interactions = len(df)
    log.info(
        "[%s] %s пользователей | %s товаров | %s взаимодействий",
        label,
        f"{n_users:,}",
        f"{n_items:,}",
        f"{n_interactions:,}",
    )
    return {"n_users": n_users, "n_items": n_items, "n_interactions": n_interactions}


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # 1. Загрузка
    df = load_interactions(RAW_DIR / "Books_5.json.gz")
    _log_step_stats("raw_5core", df)

    # 2. 10-core фильтрация
    df = apply_kcore_filter(df, k=args.k)
    _log_step_stats("after_kcore", df)

    # 3. Стратифицированная выборка
    df = subsample_users(df, args.subset_users, args.seed)
    _log_step_stats("after_sampling", df)

    # 4. Повторный 5-core
    df = apply_kcore_filter(df, k=args.subset_k)
    stats_final = _log_step_stats("after_subset_kcore", df)

    # 5. Переиндексация
    df, user2idx, item2idx = reindex(df)

    # 6. Сохранение
    log.info("Сохранение в %s ...", output_dir)
    df[["user_id", "item_id", "timestamp"]].to_parquet(
        output_dir / "interactions.parquet", index=False
    )

    with open(output_dir / "user2idx.json", "w") as f:
        json.dump(user2idx, f)
    with open(output_dir / "item2idx.json", "w") as f:
        json.dump(item2idx, f)

    stats = {
        "n_users": stats_final["n_users"],
        "n_items": stats_final["n_items"],
        "n_interactions": stats_final["n_interactions"],
        "k_core": args.k,
        "subset_users": args.subset_users,
        "subset_k": args.subset_k,
        "seed": args.seed,
    }
    with open(output_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    log.info("Общее время: %.1f сек", time.time() - t_start)
    log.info("Готово")


if __name__ == "__main__":
    main()
