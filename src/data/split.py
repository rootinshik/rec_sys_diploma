"""
Временной сплит датасета на train/val/test.

Шаги:
1. Загрузка interactions.parquet (после фильтрации и переиндексации)
2. Global split-by-timepoint: T_val = 70-й квантиль, T_test = 80-й квантиль timestamp
3. Фильтрация cold-start из val/test (юзеры и товары должны быть в train)
4. Сохранение train/val/test в data/processed/
5. Логирование размеров сплитов

Использование:
  ~/.local/bin/uv run python src/data/split.py
  ~/.local/bin/uv run python src/data/split.py --q_val 0.7 --q_test 0.8
"""

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")


def load_interactions(path: Path) -> pd.DataFrame:
    """Загрузка отфильтрованных взаимодействий."""
    log.info("Загрузка %s ...", path.name)
    df = pd.read_parquet(path)
    log.info(
        "Загружено: %s строк | %s пользователей | %s товаров",
        f"{len(df):,}",
        f"{df['user_id'].nunique():,}",
        f"{df['item_id'].nunique():,}",
    )
    return df


def temporal_split(
    df: pd.DataFrame, q_val: float = 0.7, q_test: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Разбиение по временным квантилям.

    - train: timestamp < T_val
    - val:   T_val <= timestamp < T_test
    - test:  timestamp >= T_test
    """
    t_val = df["timestamp"].quantile(q_val)
    t_test = df["timestamp"].quantile(q_test)

    log.info("T_val (q=%.2f): %d", q_val, int(t_val))
    log.info("T_test (q=%.2f): %d", q_test, int(t_test))

    train = df[df["timestamp"] < t_val].copy()
    val = df[(df["timestamp"] >= t_val) & (df["timestamp"] < t_test)].copy()
    test = df[df["timestamp"] >= t_test].copy()

    log.info(
        "До фильтрации cold-start: train=%s | val=%s | test=%s",
        f"{len(train):,}",
        f"{len(val):,}",
        f"{len(test):,}",
    )
    return train, val, test


def filter_cold_start(train: pd.DataFrame, split: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Удаляет из val/test взаимодействия с юзерами/товарами, которых нет в train."""
    n_before = len(split)
    train_users = set(train["user_id"].unique())
    train_items = set(train["item_id"].unique())

    split = split[
        split["user_id"].isin(train_users) & split["item_id"].isin(train_items)
    ].reset_index(drop=True)

    n_removed = n_before - len(split)
    log.info(
        "Cold-start фильтрация [%s]: %s -> %s (удалено %s, %.1f%%)",
        split_name,
        f"{n_before:,}",
        f"{len(split):,}",
        f"{n_removed:,}",
        n_removed / max(n_before, 1) * 100,
    )
    return split


def log_split_stats(name: str, df: pd.DataFrame) -> dict:
    """Логирует и возвращает статистику сплита."""
    n_users = df["user_id"].nunique()
    n_items = df["item_id"].nunique()
    n_interactions = len(df)
    log.info(
        "[%s] %s пользователей | %s товаров | %s взаимодействий",
        name,
        f"{n_users:,}",
        f"{n_items:,}",
        f"{n_interactions:,}",
    )
    return {
        f"{name}_n_users": n_users,
        f"{name}_n_items": n_items,
        f"{name}_n_interactions": n_interactions,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Временной сплит датасета")
    parser.add_argument(
        "--q_val", type=float, default=0.7, help="Квантиль для границы val (default: 0.7)"
    )
    parser.add_argument(
        "--q_test", type=float, default=0.8, help="Квантиль для границы test (default: 0.8)"
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=PROCESSED_DIR,
        help="Директория с interactions.parquet (default: data/processed)",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=PROCESSED_DIR,
        help="Директория для результатов (default: data/processed)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # 1. Загрузка
    df = load_interactions(args.input_dir / "interactions.parquet")

    # 2. Временной сплит
    train, val, test = temporal_split(df, args.q_val, args.q_test)

    # 3. Фильтрация cold-start
    val = filter_cold_start(train, val, "val")
    test = filter_cold_start(train, test, "test")

    # 4. Статистика и логирование
    for name, split_df in [("train", train), ("val", val), ("test", test)]:
        log_split_stats(name, split_df)

    # 5. Сохранение
    log.info("Сохранение сплитов в %s ...", output_dir)
    train.to_parquet(output_dir / "train.parquet", index=False)
    val.to_parquet(output_dir / "val.parquet", index=False)
    test.to_parquet(output_dir / "test.parquet", index=False)

    log.info("Общее время: %.1f сек", time.time() - t_start)
    log.info("Готово")


if __name__ == "__main__":
    main()
