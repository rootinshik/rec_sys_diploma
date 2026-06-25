"""Добавляет колонку author в artifacts/item_catalog.parquet из сырых метаданных."""

import gzip
import json
import re

import pandas as pd

CATALOG_PATH = "artifacts/item_catalog.parquet"
META_PATH = "data/raw/meta_Books.json.gz"


def extract_author(brand: str) -> str:
    if not brand:
        return ""
    m = re.match(r"Visit Amazon's (.+?) Page$", brand)
    if m:
        return m.group(1)
    return brand.strip()


def main():
    print("Загрузка каталога...")
    catalog = pd.read_parquet(CATALOG_PATH)
    catalog_asins = set(catalog["asin"])
    print(f"Товаров в каталоге: {len(catalog_asins)}")

    print(f"Чтение метаданных из {META_PATH}...")
    asin_to_author: dict[str, str] = {}
    with gzip.open(META_PATH, "rt") as f:
        for i, line in enumerate(f):
            if i % 500_000 == 0:
                print(f"  обработано {i:,} записей, собрано авторов: {len(asin_to_author)}")
            rec = json.loads(line)
            asin = rec.get("asin", "")
            if asin in catalog_asins:
                asin_to_author[asin] = extract_author(rec.get("brand", ""))

    print(f"Авторов найдено: {len(asin_to_author)}")
    print(f"Без автора останется: {len(catalog_asins) - len(asin_to_author)}")

    catalog["author"] = catalog["asin"].map(asin_to_author).fillna("")
    filled = (catalog["author"] != "").sum()
    print(f"Заполнено авторов: {filled} из {len(catalog)} ({100 * filled / len(catalog):.1f}%)")

    catalog.to_parquet(CATALOG_PATH, index=False)
    print(f"Сохранено: {CATALOG_PATH}")

    print("\nПримеры:")
    sample = catalog[catalog["author"] != ""].head(5)
    for row in sample.itertuples():
        print(f"  {row.author!r:30s} | {row.title[:50]}")


if __name__ == "__main__":
    main()
