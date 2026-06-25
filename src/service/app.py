"""FastAPI сервис рекомендательной системы."""

import pathlib
from contextlib import asynccontextmanager

import pandas as pd
import requests as _requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from src.service.pipeline import RecommendationPipeline

CATALOG_PATH = "artifacts/item_catalog.parquet"
POPULAR_PATH = "artifacts/predictions/popular_candidates.parquet"
STATIC_DIR = pathlib.Path(__file__).parent / "static"

_COVER_BASE = "https://images-na.ssl-images-amazon.com/images/P/{asin}.01.LZZZZZZZ.jpg"
_COVER_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
_MIN_COVER_BYTES = 2000
_cover_cache: dict[str, bytes | None] = {}


class RecommendRequest(BaseModel):
    item_ids: list[int]
    n: int = Field(default=10, ge=1, le=100)
    mode: str = Field(default="als", pattern="^(als|sasrec)$")


class RecommendedItem(BaseModel):
    item_id: int
    title: str
    score: float
    asin: str
    author: str


class CatalogItem(BaseModel):
    item_id: int
    title: str
    asin: str
    author: str


_pipeline: RecommendationPipeline | None = None
_catalog: dict[int, dict] | None = None  # item_id → {title, asin}
_catalog_sorted: list[dict] | None = None  # отсортировано по популярности desc


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline, _catalog, _catalog_sorted

    print("Загрузка каталога товаров...")
    catalog_cols = ["item_id", "title", "asin"]
    df = pd.read_parquet(CATALOG_PATH)
    if "author" not in df.columns:
        df["author"] = ""
    df = df[catalog_cols + ["author"]]
    _catalog = {
        row.item_id: {"title": row.title, "asin": row.asin, "author": row.author}
        for row in df.itertuples()
    }
    print(f"Каталог загружен: {len(_catalog)} товаров")

    print("Загрузка данных о популярности...")
    try:
        pop_df = pd.read_parquet(POPULAR_PATH, columns=["item_id", "score"])
        pop_scores: dict[int, int] = dict(zip(pop_df["item_id"], pop_df["score"]))
        print(f"Популярность загружена: {len(pop_scores)} товаров")
    except Exception as e:
        print(f"Не удалось загрузить популярность: {e}, используем нулевые веса")
        pop_scores = {}

    _catalog_sorted = sorted(
        [
            {
                "item_id": item_id,
                "title": info["title"],
                "asin": info["asin"],
                "author": info["author"],
                "pop": pop_scores.get(item_id, 0),
            }
            for item_id, info in _catalog.items()
        ],
        key=lambda x: (-x["pop"], x["item_id"]),
    )
    print("Каталог отсортирован по популярности")

    _pipeline = RecommendationPipeline()
    print("Сервис готов к работе")

    yield

    _pipeline = None
    _catalog = None
    _catalog_sorted = None


app = FastAPI(title="RecSys API", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/cover/{asin}")
def get_cover(asin: str):
    if asin in _cover_cache:
        data = _cover_cache[asin]
    else:
        url = _COVER_BASE.format(asin=asin)
        try:
            resp = _requests.get(url, headers=_COVER_HEADERS, timeout=5)
            if resp.status_code == 200 and len(resp.content) > _MIN_COVER_BYTES:
                data = resp.content
            else:
                data = None
        except Exception:
            data = None
        _cover_cache[asin] = data

    if data is None:
        raise HTTPException(status_code=404, detail="Обложка не найдена")
    return Response(content=data, media_type="image/jpeg")


@app.get("/catalog/search", response_model=list[CatalogItem])
def search_catalog(q: str = "", limit: int = 50):
    if limit > 200:
        limit = 200
    if not q:
        results = _catalog_sorted[:limit]
    else:
        q_lower = q.lower()
        results = [
            item
            for item in _catalog_sorted
            if q_lower in item["title"].lower() or q_lower in item["author"].lower()
        ][:limit]
    return [
        CatalogItem(item_id=r["item_id"], title=r["title"], asin=r["asin"], author=r["author"])
        for r in results
    ]


@app.post("/recommend", response_model=list[RecommendedItem])
def recommend(req: RecommendRequest):
    known_ids = [i for i in req.item_ids if i in _catalog]

    if len(known_ids) < 3:
        raise HTTPException(
            status_code=422,
            detail=f"Необходимо минимум 3 известных товара в истории, получено {len(known_ids)}",
        )

    if req.mode == "sasrec":
        results = _pipeline.reranker.rank_all(known_ids, top_n=req.n)
    else:
        results = _pipeline.recommend(known_ids, n=req.n)

    return [
        RecommendedItem(
            item_id=item_id,
            title=_catalog[item_id]["title"],
            score=score,
            asin=_catalog[item_id]["asin"],
            author=_catalog[item_id]["author"],
        )
        for item_id, score in results
        if item_id in _catalog
    ]
