"""
Скачивание датасета Amazon Books 5-core (версия 2018, Jianmo Ni et al.).

Файлы:
  - Books_5.json.gz    : взаимодействия (user, item, rating, timestamp, reviewText, helpful)
  - meta_Books.json.gz : метаданные товаров (title, description, category, imUrl)

Источник: https://nijianmo.github.io/amazon/index.html
"""

import gzip
import json
import logging
import urllib.request
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")

# URL файлов датасета Amazon Books 2018 (Jianmo Ni et al.)
URLS = {
    "Books_5.json.gz": (
        "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/"
        "categoryFilesSmall/Books_5.json.gz"
    ),
    "meta_Books.json.gz": (
        "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Books.json.gz"
    ),
}


def download_file(url: str, dest: Path) -> None:
    """Скачивает файл во временный файл, затем атомарно переименовывает."""
    if dest.exists():
        log.info("Пропуск: %s уже существует", dest.name)
        return

    log.info("Скачивание %s ...", dest.name)
    tmp = dest.with_suffix(dest.suffix + ".tmp")

    def progress(block_num: int, block_size: int, total_size: int) -> None:
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 / total_size)
            mb_down = downloaded / 1e9
            mb_total = total_size / 1e9
            print(f"\r  {pct:.1f}%  ({mb_down:.2f} / {mb_total:.2f} ГБ)", end="", flush=True)

    try:
        urllib.request.urlretrieve(url, tmp, reporthook=progress)
        print()
        tmp.rename(dest)
        log.info("Сохранено: %s", dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def verify_gzip(path: Path, n_lines: int = 3) -> None:
    """Читает первые n строк для проверки корректности gzip JSON."""
    log.info("Проверка %s ...", path.name)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_lines:
                break
            obj = json.loads(line)
            log.info("  строка %d: ключи %s", i, list(obj.keys())[:6])
    log.info("Файл %s корректен", path.name)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for filename, url in URLS.items():
        download_file(url, RAW_DIR / filename)

    log.info("Проверка скачанных файлов ...")
    for filename in URLS:
        verify_gzip(RAW_DIR / filename)

    log.info("Готово")


if __name__ == "__main__":
    main()
