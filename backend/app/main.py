"""
校园失物招领 Agent · 服务入口（M0）
====================================
启动：
    python -m uvicorn backend.app.main:app --port 8100

M0 只做一件事：把一段口语描述 → 结构化属性 + 缺了哪些字段。
"""

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .schemas import ExtractResult
from .services.extractor import extract

app = FastAPI(
    title="校园失物招领 Agent",
    description="M0：文本 → 结构化属性（规则版 baseline）",
    version="0.1.0",
)


class ExtractIn(BaseModel):
    text: str = Field(min_length=3, max_length=500, description="用户的口语化描述")


@app.get("/")
def root():
    return {"service": "campus-lost-found-agent", "stage": "M0", "version": "0.1.0"}


@app.post("/agent/extract", response_model=ExtractResult, summary="抽取结构化属性")
def agent_extract(payload: ExtractIn):
    return extract(payload.text)


@app.get("/agent/dict", summary="看看词典里有哪些地点/品类")
def agent_dict():
    from .services.extractor import load_campus
    campus = load_campus()
    return {
        "categories": campus.get("categories", []),
        "region_count": len(campus.get("regions", [])),
        "sample_regions": [r["name"] for r in campus.get("regions", [])][:8],
    }
