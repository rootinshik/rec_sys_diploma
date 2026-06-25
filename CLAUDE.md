# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Проект

Дипломная работа: двухуровневая рекомендательная система (recall → rerank) для Amazon Books dataset.
Ключевая гипотеза — текстовые эмбеддинги товаров улучшают качество ранжирования по сравнению с ID-only подходами.

## Язык и стиль

- Комментарии в коде, логирование, print() — на русском языке
- Общение с пользователем — на русском
- Без эмодзи в коде и логах
- В print() НЕ использовать табы и пробелы для выравнивания — только чистые f-строки

## Окружение и команды

```bash
# Пакетный менеджер — uv (не в PATH)
~/.local/bin/uv run python <script.py>
~/.local/bin/uv add <package>
~/.local/bin/uv run jupyter lab

# Линтер и форматтер
~/.local/bin/uv run ruff check src/ tests/
~/.local/bin/uv run ruff format src/ tests/

# Тесты (pytest) — юнит-тесты ядра моделей на синтетических фикстурах
~/.local/bin/uv run pytest          # весь набор
~/.local/bin/uv run pytest tests/test_metrics.py -v   # один файл

# MLflow UI
~/.local/bin/uv run mlflow ui --backend-store-uri file:./mlruns

# Пайплайн данных (запускать последовательно)
~/.local/bin/uv run python src/data/download.py        # скачивание Amazon Books 5-core в data/raw/
~/.local/bin/uv run python src/data/filter.py           # 10-core + сэмплирование → data/processed/
~/.local/bin/uv run python src/data/split.py            # temporal split → train/val/test.parquet
~/.local/bin/uv run python src/data/text_preprocessing.py  # тексты → data/processed/item_texts.parquet
~/.local/bin/uv run python src/data/embed_items.py      # эмбеддинги → artifacts/item_nomic_embs.pt

# Обучение моделей (запускать после пайплайна данных)
~/.local/bin/uv run python src/models/als.py            # ALS + FAISS HNSW → artifacts/models/
~/.local/bin/uv run python src/models/sasrec.py         # SASRec Hybrid (popularity-aware + logQ) → artifacts/models/sasrec_hybrid_best.pt

# Сервис (локально) — FastAPI + встроенный веб-UI на http://localhost:8000/
~/.local/bin/uv run uvicorn src.service.app:app --host 0.0.0.0 --port 8000

# Сервис (Docker)
docker compose -f docker/docker-compose.yml up --build   # API + веб-UI (8000)
```

- Python 3.10 (файл `.python-version`)
- Конфигурация ruff: line-length=100, target-version py310, правила `E, F, W, I` (pycodestyle, pyflakes, whitespace, isort), двойные кавычки
- Тесты (pytest) — юнит-тесты ядра моделей в `tests/` на синтетических фикстурах (без artifacts/data, гоняются в CI); качество моделей по-прежнему валидируется через ноутбуки и метрики
- CI: GitHub Actions (`.github/workflows/ci.yml`) на push/PR — `ruff check` + `ruff format --check` + `pytest`

## Архитектура

```
src/
├── data/                  # Пайплайн данных: загрузка, фильтрация, сплит, эмбеддинги
├── models/
│   ├── config.py          # Лучшие гиперпараметры ALS и SASRec (из ноутбуков 04, 07b)
│   ├── als.py             # ALSRecaller (folding-in + FAISS) + train/save артефактов
│   ├── sasrec.py          # SASRecHybrid + SASRecReranker (inference) + train-точка входа
│   └── sasrec_common.py   # Общие компоненты ноутбуков 05–07: Dataset, Backbone, train/eval
└── service/
    ├── app.py             # FastAPI: POST /recommend, GET /health, GET / (веб-UI)
    ├── pipeline.py        # ALS recall → SASRec Hybrid rerank
    └── static/index.html  # Веб-UI: выбор книг, отображение рекомендаций с обложками
tests/            # Юнит-тесты ядра моделей (pytest, синтетические фикстуры)
.github/workflows/ # CI: ruff + pytest
notebooks/        # Исследования: EDA, обучение моделей, evaluation
artifacts/        # Обученные модели, FAISS-индексы, эмбеддинги, предикты
data/             # raw/ и processed/ данные (gitignored)
docs/             # system_design.md — полная техническая спецификация
docker/           # Dockerfile (API + веб-UI), docker-compose.yml
```

### Двухэтапный пайплайн

1. **Recall** (ALS или Popular) — из всего каталога → top-K кандидатов
   - ALS: folding-in user-вектора на лету + FAISS ANN-поиск
   - Popular: предвычисленный список (baseline)
2. **Rerank** (SASRec) — из K кандидатов → top-N рекомендаций
   - SASRec ID-only (baseline), Text-only (ablation), Hybrid (основная модель)
   - Hybrid: `e_i = ID_emb(i) + proj(nomic_emb(i))`, nomic заморожен

Система stateless: user_id не хранится, история передаётся в каждом запросе.

### Данные

- Amazon Books 5-core → 10-core фильтрация → стратифицированная выборка ~150K пользователей
- Temporal split: T_val=70-й квантиль, T_test=80-й квантиль timestamp
- Текстовые эмбеддинги: `nomic-ai/nomic-embed-text-v1.5` (768-dim, замороженные)
- Маппинги `user2idx.json` / `item2idx.json` — 0-based индексы, создаются в `filter.py`
- Nomic требует префикс `'search_document: '` перед текстом при генерации эмбеддингов

### Пайплайн данных (src/data/)

Скрипты запускаются последовательно, каждый зависит от результатов предыдущего:
1. `download.py` — скачивает сырые .json.gz в `data/raw/`
2. `filter.py` — 10-core фильтрация + стратифицированная выборка + реиндексация → `data/processed/`
3. `split.py` — temporal split с фильтрацией cold-start → `train/val/test.parquet`
4. `text_preprocessing.py` — очистка HTML/URL, конкатенация title+description+reviews, обрезка до 1024 токенов → `item_texts.parquet`
5. `embed_items.py` — генерация 768-dim эмбеддингов через nomic → `artifacts/item_nomic_embs.pt`

`add_authors.py` — вспомогательный шаг вне основного пайплайна: добавляет колонку `author` в `artifacts/item_catalog.parquet` из сырых метаданных (для отображения в веб-UI).

### sasrec_common.py — интерфейс моделей

Все SASRec-модели (ноутбуки 05–07) наследуют `SASRecBackbone` и обязаны реализовать:
- `get_item_emb(item_ids: Tensor) -> Tensor` — эмбеддинги для конкретных items
- `get_all_item_embs() -> Tensor` — матрица всех item-эмбеддингов (vocab_size × embed_dim)
- `forward(seq: Tensor) -> Tensor` — вызывает `self.encode(item_emb, seq)`

**Индексация items**: `PAD_IDX=0`, внутри модели items хранятся со сдвигом +1 (item_id в данных = индекс в эмбеддинге - 1). `generate_predictions` автоматически применяет `-1` при сохранении предиктов.

**Два варианта negative sampling**:
- `SASRecDataset` + `train_epoch` — uniform negatives, без logQ correction (старый baseline, ноутбуки 05–07)
- `PopularitySampledDataset` + `train_epoch_logq` — popularity-aware (`q ∝ (pop+1)^alpha`) с logQ correction (ноутбук 07b и `src/models/sasrec.py`)

### Сервис

`pipeline.py` использует `artifacts/models/sasrec_hybrid_best.pt` (модель из 07b, popularity-aware + logQ). В `RecommendationPipeline` SASRec (torch) загружается до ALS (faiss) — иначе segfault на MPS/macOS (тот же порядок, что и `import torch` до faiss). Score blending инфраструктура есть в `SASRecReranker.rerank` (параметры `als_scores`/`als_weight`) для экспериментов в `notebooks/08_evaluation.ipynb`, но в production-pipeline не используется (best α=0 эмпирически).

`app.py` принимает `mode: "als" | "sasrec"` в `POST /recommend`, кэширует обложки книг с Amazon (`_cover_cache`), читает каталог из `artifacts/item_catalog.parquet` и популярные кандидаты из `artifacts/predictions/popular_candidates.parquet`.

## Соглашения

- **Device**: MPS (Apple Silicon) для обучения, CPU для инференса и замеров latency
- **MLflow**: используется только для экспериментов с моделями (не для пайплайна данных). Tracking URI `file:./mlruns`, метрики без слешей (например `val_recall_at_100`, не `val/recall@100`)
- **Исследования** — в Jupyter-ноутбуках; финальный код моделей — в `src/models/`
- **Матрица экспериментов**: 2 recaller × 3 reranker + SASRec full (10 конфигураций)
- **Гиперпараметры**: определяются в ноутбуках, подбор через Optuna
- **Git**: одна ветка main, прогресс в `docs/todo.md`
- Подробная архитектура и обоснования решений — в `docs/system_design.md`
