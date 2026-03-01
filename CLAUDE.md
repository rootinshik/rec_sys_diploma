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
~/.local/bin/uv run ruff check src/
~/.local/bin/uv run ruff format src/

# MLflow UI
~/.local/bin/uv run mlflow ui --backend-store-uri file:./mlruns
```

- Python 3.10 (файл `.python-version`)
- Конфигурация ruff: line-length=100, target-version py310
- Тесты (pytest) не используются — валидация через ноутбуки и MLflow-метрики

## Архитектура

```
src/
├── data/         # Пайплайн данных: загрузка, фильтрация, сплит, эмбеддинги
├── models/       # Финальный код ALS + SASRec Hybrid (импортируется сервисом)
└── service/      # FastAPI (app.py, pipeline.py) + Streamlit UI (ui.py)
notebooks/        # Исследования: EDA, обучение моделей, evaluation
artifacts/        # Обученные модели, FAISS-индексы, эмбеддинги, предикты
data/             # raw/ и processed/ данные (gitignored)
docs/             # system_design.md — полная техническая спецификация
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
- Temporal split: T_val=80-й квантиль, T_test=90-й квантиль timestamp
- Текстовые эмбеддинги: `nomic-ai/nomic-embed-text-v1.5` (768-dim, замороженные)

## Соглашения

- **Device**: MPS (Apple Silicon) для обучения, CPU для инференса и замеров latency
- **MLflow**: tracking URI `file:./mlruns`, метрики без слешей (например `val_recall_at_100`, не `val/recall@100`)
- **Исследования** — в Jupyter-ноутбуках; финальный код моделей — в `src/models/`
- **Матрица экспериментов**: 2 recaller × 3 reranker + SASRec full (10 конфигураций)
- **Гиперпараметры**: определяются в ноутбуках, подбор через Optuna
- **Git**: одна ветка main, прогресс в `docs/todo.md`
- Подробная архитектура и обоснования решений — в `docs/system_design.md`
