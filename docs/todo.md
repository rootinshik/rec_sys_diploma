# TODO: Рекомендательная система (дипломная работа)

## Контекст

Проект — двухуровневая рекомендательная система (recall → rerank) для Amazon Books dataset. System design написан, кода пока нет. Нужно реализовать весь проект поэтапно: от данных до сервиса.

**Обязательные инструменты**: mlflow (трекинг экспериментов), uv (пакетный менеджер), ruff (линтер/форматтер).

**Решения**: исследования в ноутбуках, финальный код моделей (ALS, SASRec Hybrid) — в `src/models/`. Тесты не нужны.

---

## Этап 0. Инициализация проекта

- [ ] Создать структуру каталогов:
  ```
  rec_sys_diploma/
  ├── pyproject.toml          # uv, ruff конфигурация, зависимости
  ├── src/
  │   ├── data/               # загрузка, фильтрация, сплит
  │   ├── models/             # финальный код ALS + SASRec Hybrid
  │   └── service/            # FastAPI, Streamlit
  ├── notebooks/              # ноутбуки с моделями и исследованиями
  ├── data/                   # raw/processed данные (в .gitignore)
  ├── artifacts/              # модели, индексы, эмбеддинги (в .gitignore)
  ├── docs/                   # system_design.md (уже есть)
  └── docker/
  ```
- [ ] Настроить `pyproject.toml`: uv, ruff (rules, line-length), базовые зависимости
- [ ] Инициализировать git-репозиторий, `.gitignore` (data/, artifacts/, __pycache__, .venv, mlruns/)
- [ ] Настроить ruff (ruff check/format)
- [ ] Настроить MLflow (локальный tracking, `mlflow.set_tracking_uri("file:./mlruns")`)

---

## Этап 1. Данные (загрузка, сокращение, предобработка)

### 1.1 Загрузка сырых данных
- [ ] Скрипт `src/data/download.py` — скачивание Amazon Books 5-core (interactions + metadata + reviews)
- [ ] Сохранение в `data/raw/`

### 1.2 Фильтрация и сэмплирование
- [ ] Скрипт `src/data/filter.py`:
  - 10-core фильтрация (>= 10 взаимодействий у пользователя И товара)
  - Стратифицированная выборка ~150K пользователей (три страты по активности: low/mid/high, границы p33/p66)
  - Повторный 5-core (убрать товары, потерявшие покрытие)
  - Сохранение в `data/processed/`
- [ ] Логирование статистик в MLflow (кол-во юзеров, товаров, взаимодействий на каждом шаге)

### 1.3 Временной сплит
- [ ] Скрипт `src/data/split.py`:
  - Global split-by-timepoint: T_val = 80-й квантиль, T_test = 90-й квантиль timestamp
  - Фильтрация cold-start из val/test (юзеры и товары должны быть в train)
  - Сохранение train/val/test в `data/processed/`
  - Логирование размеров сплитов в MLflow

### 1.4 Предобработка текста и эмбеддинги
- [ ] Скрипт `src/data/text_preprocessing.py`:
  - Удаление HTML, нормализация пробелов, удаление URL, не-Unicode символов
  - Конкатенация: `{title}. {description} Review 1: ... Review 2: ... Review 3: ...`
  - Топ-3 отзыва по helpful votes; fallback без отзывов
  - Обрезка до 1024 токенов
- [ ] Скрипт `src/data/embed_items.py`:
  - Генерация эмбеддингов через nomic-ai/nomic-embed-text-v1.5
  - Сохранение `artifacts/item_nomic_embs.pt`
  - Логирование размерности и кол-ва эмбеддингов в MLflow

---

## Этап 2. Исследования (Jupyter notebooks + MLflow)

Исследования — в ноутбуках. Финальный код моделей (ALS, SASRec Hybrid) — в `src/models/`, сервис импортирует оттуда.

### 2.1 EDA (сырые данные)
- [ ] `notebooks/01_eda_raw.ipynb` — анализ данных до предобработки:
  - Распределения активности пользователей и товаров
  - Временные паттерны
  - Статистики текстовых полей (длины, наличие отзывов)

### 2.2 EDA (после предобработки)
- [ ] `notebooks/02_eda_processed.ipynb` — анализ данных после фильтрации, сплита, эмбеддингов:
  - Распределения по train/val/test
  - Покрытие cold-start фильтрации
  - Визуализация текстовых эмбеддингов (t-SNE/UMAP)

### 2.3 Recaller: Popular
- [ ] `notebooks/03_popular.ipynb`:
  - Предвычисленный список популярных товаров по train
  - Метрики: Recall@K, Coverage@K (K=100, 500, 1000)
  - **MLflow**: логирование метрик
  - Сохранение предиктов на test в `artifacts/predictions/popular_candidates.parquet`

### 2.4 Recaller: ALS
- [ ] `notebooks/04_als.ipynb`:
  - ALS (библиотека `implicit`): обучение, подбор гиперпараметров
  - Folding-in для stateless инференса
  - FAISS индекс (IndexHNSWFlat, M=32, efConstruction=200, efSearch=128)
  - Метрики: Recall@K, Coverage@K (K=100, 500, 1000)
  - **MLflow**: логирование параметров, метрик, артефактов (модель, индекс)
  - Сохранение предиктов на test в `artifacts/predictions/als_candidates.parquet`

### 2.5 SASRec ID-only
- [ ] `notebooks/05_sasrec_id.ipynb`:
  - Реализация SASRec в PyTorch (целиком в ноутбуке)
  - Item представлен только обучаемым ID embedding
  - Обучение: next-item prediction, BCE с random negatives, L=50
  - **MLflow**: логирование loss-кривых, гиперпараметров, чекпоинтов
  - Сохранение предиктов на test в `artifacts/predictions/sasrec_id_preds.parquet`

### 2.6 SASRec Text-only
- [ ] `notebooks/06_sasrec_text.ipynb`:
  - ID embedding заменён на замороженный nomic-эмбеддинг
  - Обучение аналогично 2.5
  - **MLflow**: логирование loss-кривых, гиперпараметров, чекпоинтов
  - Сохранение предиктов на test в `artifacts/predictions/sasrec_text_preds.parquet`

### 2.7 SASRec Hybrid
- [ ] `notebooks/07_sasrec_hybrid.ipynb`:
  - `e_i = ID_emb(i) + proj(nomic_emb(i))`, nomic заморожен, проекция обучается
  - Обучение аналогично 2.5
  - **MLflow**: логирование loss-кривых, гиперпараметров, чекпоинтов
  - Сохранение предиктов на test в `artifacts/predictions/sasrec_hybrid_preds.parquet`

### 2.8 Evaluation pipeline
- [ ] `notebooks/08_evaluation.ipynb`:
  - Загрузка предиктов всех моделей из `artifacts/predictions/`
  - Матрица экспериментов: 2 recaller × 3 reranker + SASRec full
  - Метрики reranker: NDCG@K, HR@K, MRR (K=10, 20)
  - Beyond-accuracy: Diversity@K, Novelty@K
  - Замер latency: p50/p95, CPU, batch=1, 100 warmup + 1000 замеров
  - Итоговая таблица сравнения всех конфигураций
  - **MLflow**: все метрики для каждой конфигурации

### 2.9 Финальный код моделей в src/models/
- [ ] `src/models/als.py` — ALS: обучение, folding-in, FAISS индекс
- [ ] `src/models/sasrec.py` — SASRec Hybrid: архитектура, обучение, инференс
- [ ] Сохранение лучших артефактов в `artifacts/`:
  - ALS модель + FAISS индекс
  - SASRec Hybrid веса
  - Popular items список
  - Item каталог (id → title)

---

## Этап 3. Построение сервиса

В сервис переносится только одна конфигурация: **ALS** (recaller) + **SASRec Hybrid** (reranker). Остальные варианты (Popular, ID-only, Text-only, SASRec full) — только для исследования в ноутбуках.

### 3.1 FastAPI
- [ ] `src/service/app.py`:
  - `POST /recommend` — вход: `{item_ids: [...], n: 10}`, выход: `[{item_id, title, score}]`
  - `GET /health` — `{status: "ok"}`
  - Валидация: `len(item_ids) < 3` → HTTP 422; неизвестные item_id фильтруются
  - Загрузка моделей/индексов при старте (lifespan)
- [ ] `src/service/pipeline.py`:
  - Recaller: ALS folding-in → FAISS → top-K
  - Reranker: SASRec Hybrid forward pass → top-N
  - Импортирует модели из `src/models/`

### 3.2 Streamlit UI
- [ ] `src/service/ui.py`:
  - Выбор >= 3 книг из каталога (поиск по названию)
  - Отображение рекомендаций (обложка по URL из metadata, название, описание, скор)
  - Обложки загружаются на лету по `imUrl` / Open Library API; placeholder если недоступна
  - Обращение к FastAPI через requests

### 3.3 Docker
- [ ] `docker/Dockerfile` — FastAPI сервис
- [ ] `docker/docker-compose.yml` — оркестрация (API + UI)

---

## Этап 4. (Опционально) Генерация описаний книг через LLM

- [ ] Исследование локальных LLM для генерации саммари на русском языке:
  - Критерии: качество русского текста, размер модели (Apple Silicon, ~16 GB RAM), скорость
  - Кандидаты: Qwen2.5, Gemma 2, LLaMA 3 и др.
  - Запуск через ollama / llama.cpp / vllm
  - Тест на 10-20 книгах, выбор лучшей модели
- [ ] Скрипт `src/data/generate_summaries.py`:
  - Вход: title + description + top-3 отзывов из metadata
  - Промпт: сгенерировать краткое описание книги на русском (2-3 предложения)
  - Предвычисление для всех товаров в каталоге, сохранение в `artifacts/item_summaries.parquet`
  - Fallback для товаров без description: саммари только из title
- [ ] Обновление `src/service/ui.py` — отображение описания в карточке рекомендации
- [ ] Обновление API: добавить поле `summary` в ответ `/recommend`

---

## Этап 5. (Опционально) Исправление exposure bias

- [ ] Исследование в `notebooks/09_exposure_bias.ipynb`:
  - Разделить train по времени: `train_early` (~80%) и `train_late` (~20%)
  - Обучить отдельный `ALS_neg` только на `train_early` (без утечки целевой переменной)
  - Сгенерировать top-K кандидатов от `ALS_neg` для каждого пользователя
  - Hard negatives = кандидаты `ALS_neg`, с которыми пользователь НЕ взаимодействовал во всём train
  - Переобучить SASRec Hybrid с hard negatives вместо random negatives
  - Сравнение метрик до/после через MLflow
- [ ] Обновление `src/models/sasrec.py` — добавить поддержку hard negatives в обучение

---

## Верификация

- [ ] `ruff check` и `ruff format` проходят без ошибок на src/
- [ ] MLflow содержит все эксперименты с метриками
- [ ] Сервис стартует в Docker и отвечает на запросы
- [ ] Итоговая таблица метрик совпадает с матрицей экспериментов из system_design.md

---

## Ключевые файлы

| Файл | Назначение |
|------|-----------|
| `pyproject.toml` | Зависимости, ruff, uv конфигурация |
| `src/data/` | Пайплайн данных (загрузка, фильтрация, сплит, эмбеддинги) |
| `src/models/` | Финальный код ALS + SASRec Hybrid |
| `src/service/` | FastAPI + Streamlit + инференс-пайплайн |
| `notebooks/01-09` | EDA (x2), popular, ALS, SASRec (x3), evaluation, exposure bias |
| `artifacts/predictions/` | Предикты всех моделей на test set |
| `artifacts/` | Обученные модели и индексы |
