# Двухуровневая рекомендательная система для Amazon Books

<p align="center">
  <img src="https://github.com/rootinshik/rec_sys_diploma/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.0+">
  <img src="https://img.shields.io/badge/FAISS-1.7+-0467DF?logo=meta&logoColor=white" alt="FAISS 1.7+">
  <img src="https://img.shields.io/badge/implicit-0.7+-FF6F00" alt="implicit 0.7+">
  <img src="https://img.shields.io/badge/Transformers-4.36+-FFD21E?logo=huggingface&logoColor=black" alt="Transformers 4.36+">
  <img src="https://img.shields.io/badge/FastAPI-0.110+-009688?logo=fastapi&logoColor=white" alt="FastAPI 0.110+">
  <img src="https://img.shields.io/badge/MLflow-2.10+-0194E2?logo=mlflow&logoColor=white" alt="MLflow 2.10+">
  <img src="https://img.shields.io/badge/Optuna-3.5+-2C5BB4?logo=optuna&logoColor=white" alt="Optuna 3.5+">
  <img src="https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&logoColor=white" alt="uv">
  <img src="https://img.shields.io/badge/ruff-linted-D7FF64?logo=ruff&logoColor=black" alt="ruff">
  <img src="https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white" alt="Docker">
</p>

Дипломная работа: двухуровневая рекомендательная система (recall -> rerank) для датасета Amazon Books.

**Ключевая гипотеза** -- текстовые эмбеддинги товаров улучшают качество ранжирования по сравнению с ID-only подходами.

## Архитектура

Система состоит из двух этапов:

1. **Recall** (ALS / Popular) -- из всего каталога отбираются top-K кандидатов
   - ALS: folding-in user-вектора на лету + FAISS ANN-поиск
   - Popular: предвычисленный список (baseline)

2. **Rerank** (SASRec) -- из K кандидатов выбираются top-N рекомендаций
   - SASRec ID-only (baseline)
   - SASRec Text-only (ablation)
   - SASRec Hybrid: `e_i = ID_emb(i) + proj(nomic_emb(i))` (основная модель)

Система stateless: user_id не хранится, история передается в каждом запросе.

## Структура проекта

```
rec_sys_diploma/
├── src/
│   ├── data/               # Пайплайн данных
│   │   ├── download.py     # Скачивание Amazon Books 5-core
│   │   ├── filter.py       # 10-core фильтрация + стратифицированная выборка
│   │   ├── split.py        # Временной сплит train/val/test
│   │   ├── text_preprocessing.py  # Очистка текстов, конкатенация с отзывами
│   │   └── embed_items.py  # Генерация nomic-эмбеддингов
│   ├── models/
│   │   ├── config.py       # Лучшие гиперпараметры из Optuna (ALS + SASRec)
│   │   ├── sasrec_common.py  # Общие компоненты: Dataset, Backbone, train/eval
│   │   ├── als.py          # Обучение ALS + ALSRecaller (inference)
│   │   └── sasrec.py       # Обучение SASRec Hybrid + SASRecReranker (inference)
│   └── service/            # FastAPI (app.py, pipeline.py) + веб-UI (static/index.html)
├── tests/                  # Юнит-тесты ядра моделей (синтетические фикстуры)
├── .github/workflows/      # CI: ruff + pytest
├── notebooks/              # Jupyter-ноутбуки: EDA, обучение, evaluation
├── data/                   # Сырые и обработанные данные (не в git)
│   ├── raw/                # Amazon Books 5-core (json.gz)
│   └── processed/          # Отфильтрованные данные, сплиты, тексты
├── artifacts/              # Модели, FAISS-индексы, эмбеддинги (не в git)
│   └── models/             # Обученные чекпоинты ALS + SASRec Hybrid
├── docs/                   # system_design.md, todo.md
├── docker/                 # Dockerfile, docker-compose.yml
├── pyproject.toml          # Зависимости, конфигурация ruff
└── README.md
```

## Данные

- **Источник**: Amazon Books 5-core (Jianmo Ni et al., 2018)
- **Полный 10-core**: 609 760 пользователей, 300 795 товаров, 16 820 587 взаимодействий
- **Фильтрация**: 5-core -> 10-core -> стратифицированная выборка ~150K пользователей -> повторный 5-core
- **Сплит**: global split-by-timepoint (T_val = 70-й квантиль, T_test = 80-й квантиль timestamp)
- **Текстовые эмбеддинги**: nomic-ai/nomic-embed-text-v1.5 (768-dim, замороженные), префикс `search_document: `

## Установка и настройка

### Требования

- Python 3.10
- [uv](https://docs.astral.sh/uv/) -- пакетный менеджер

### Установка зависимостей проекта

```bash
uv sync
```

### Запуск пайплайна данных

Скрипты запускаются последовательно из корня проекта:

```bash
# 1. Скачивание сырых данных (~4 ГБ)
uv run python src/data/download.py

# 2. Фильтрация и сэмплирование
uv run python src/data/filter.py

# 3. Временной сплит train/val/test
uv run python src/data/split.py

# 4. Предобработка текстов (очистка + конкатенация с отзывами)
uv run python src/data/text_preprocessing.py

# 5. Генерация текстовых эмбеддингов (~3 часа на MPS)
uv run python src/data/embed_items.py
```

### Обучение финальных моделей

После пайплайна данных можно переобучить модели с нуля (гиперпараметры берутся из `src/models/config.py`):

```bash
# ALS: обучение + FAISS HNSW индекс -> artifacts/models/
uv run python src/models/als.py

# SASRec Hybrid: обучение с early stopping -> artifacts/models/
uv run python src/models/sasrec.py
```

### Jupyter-ноутбуки

```bash
uv run jupyter lab
```

Ноутбуки в папке `notebooks/` содержат EDA, обучение моделей и evaluation.

### Линтер и форматтер

```bash
uv run ruff check src/ tests/
uv run ruff format src/ tests/
```

### Тесты

Юнит-тесты ядра моделей (`src/models/`) на синтетических фикстурах — реальные чекпоинты и данные не требуются, поэтому тесты запускаются где угодно, включая CI:

```bash
uv run pytest          # весь набор
uv run pytest -v       # с детализацией по тестам
```

Покрытие: метрики (NDCG/HR/MRR/Recall), архитектура SASRecHybrid (формы, causality, hybrid-композиция `id + proj(nomic)`, заморозка nomic, PAD), датасеты (паддинг, negative sampling, logQ), ALS folding-in и SASRecReranker.

CI (GitHub Actions, [.github/workflows/ci.yml](.github/workflows/ci.yml)) на каждый push/PR прогоняет `ruff check`, `ruff format --check` и `pytest`.

### MLflow UI

```bash
uv run mlflow ui --backend-store-uri file:./mlruns
```

## Матрица экспериментов

| Recaller | Reranker | Описание |
|----------|----------|----------|
| Popular | SASRec ID-only | Baseline |
| Popular | SASRec Text-only | Ablation |
| Popular | SASRec Hybrid | Popular + текст |
| ALS | SASRec ID-only | ALS baseline |
| ALS | SASRec Text-only | ALS + ablation |
| ALS | SASRec Hybrid | **Основная конфигурация** |

### Метрики

- **Recall**: Recall@K, Coverage@K (K=100, 500, 1000)
- **Rerank**: NDCG@K, HR@K, MRR (K=10, 20)
- **Beyond-accuracy**: Diversity@K, Novelty@K
- **Latency**: p50/p95, CPU, batch=1

## Результаты

Качество ранжирования на тесте (NDCG@10 / HR@10 / MRR, выборка 69 392 пользователей, 95% CI — percentile bootstrap, 1000 итераций).

| Конфигурация | NDCG@10 | HR@10 | MRR |
|--------------|--------:|------:|----:|
| Popular (standalone) | 0.0032 | 0.0150 | 0.0048 |
| ALS (standalone) | 0.0105 | 0.0440 | 0.0157 |
| ALS + SASRec ID-only | 0.0072 | 0.0329 | 0.0111 |
| ALS + SASRec Text-only | 0.0088 | 0.0380 | 0.0138 |
| **ALS + SASRec Hybrid** (production) | **0.0126** | **0.0526** | **0.0193** |


## Сервис

В production-сервис перенесена одна конфигурация: **ALS + SASRec Hybrid**.

```bash
# FastAPI (API + веб-UI на http://localhost:8000/)
uv run uvicorn src.service.app:app --host 0.0.0.0 --port 8000

# Docker
docker compose -f docker/docker-compose.yml up
```

### API

```
POST /recommend
  Body: {"item_ids": [1, 2, 3], "n": 10, "mode": "als"}   # mode: "als" | "sasrec"
  Response: [{"item_id": 42, "title": "...", "author": "...", "score": 0.95, "asin": "B00EXAMPLE"}, ...]

GET /health
  Response: {"status": "ok"}
```

## Стек

- **ML**: PyTorch, implicit (ALS), faiss-cpu, sentence-transformers
- **Текстовые эмбеддинги**: nomic-ai/nomic-embed-text-v1.5
- **Эксперименты**: MLflow, Optuna
- **Данные**: pandas, pyarrow
- **Сервис**: FastAPI (+ статический веб-UI)
- **Инфраструктура**: Docker, uv, ruff
