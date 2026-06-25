FROM python:3.10-slim

WORKDIR /app

# Системные зависимости для faiss-cpu и компиляции
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# uv для управления зависимостями
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Копируем файлы проекта
COPY pyproject.toml uv.lock ./
COPY src/ src/

# Устанавливаем зависимости без dev-пакетов (ноутбуки, optuna не нужны в сервисе)
RUN uv sync --frozen --no-dev

# Артефакты монтируются через volume — не копируем в образ
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "src.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
