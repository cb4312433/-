"""统一的物品属性结构（M0 的核心契约）

为什么先用一个严格的 Pydantic 模型？
- 后面无论用"规则抽取"还是"大模型抽取"，**输出格式必须一样**
- 这样你可以把两种实现对比（eval 里正好是一组对照实验）
- 字段缺失就落在 missing_fields 里，驱动 M2 的"追问"
"""
from pydantic import BaseModel, Field


class ItemAttributes(BaseModel):
    """从一段口语描述里抽出来的结构化属性"""
    category: str | None = Field(default=None, description="品类，如 电子数码")
    brand: str | None = Field(default=None, description="品牌，如 索尼")
    model: str | None = Field(default=None, description="型号，如 WH-1000XM5")
    color: str | None = Field(default=None, description="颜色")
    distinctive_features: str | None = Field(default=None, description="独特特征")
    location_norm: str | None = Field(default=None, description="规范化地点，如 教学楼B栋-3楼")
    time_hint: str | None = Field(default=None, description="时间线索，原文保留")


class ExtractResult(BaseModel):
    """抽取接口的返回"""
    attributes: ItemAttributes
    missing_fields: list[str] = []      # 缺哪些关键字段（M2 的追问依据）
    method: str = "rule"                # rule / llm，便于 eval 分组对比
    raw_text: str


class PostType(BaseModel):
    pass
