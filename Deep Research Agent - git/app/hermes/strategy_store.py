"""
策略存储 — Hermes 自我进化系统的记忆模块

职责：将进化过程中发现的有效策略持久化到 MongoDB，供后续查询复用。

数据流：
1. Hermes 发现某个 pattern 进化后质量提升 → save_strategy() 存入 MongoDB
2. 后续遇到类似 pattern → find_strategy() 从 MongoDB 查找匹配策略
3. 找到匹配策略 → 直接应用 evolved_fragment，无需重新进化

与 MongoDB 的关系：
- 复用 app/storage/mongodb_client.py 的数据库连接配置
- 使用独立的 "strategies" 集合，与 papers/chunks/reviews 隔离
"""
from motor.motor_asyncio import AsyncIOMotorClient
from pymongo import UpdateOne
from datetime import datetime, timezone
from typing import Optional
from app.core.config import settings
from app.core.logger import logger


# 创建独立的 MongoDB 连接（与 mongodb_client 共用同一数据库）
_client = AsyncIOMotorClient(settings.mongo.url)
_db = _client[settings.mongo.db_name]
_strategies = _db["strategies"]


async def ensure_indexes():
    """
    确保 strategies 集合的索引已创建。

    索引设计说明：
    - pattern_type + quality_gain 复合索引：按类型查询时按质量降序排列
    - original_fragment 文本索引：支持模糊搜索匹配的原始片段
    """
    await _strategies.create_index(
        [("pattern_type", 1), ("quality_gain", -1)]
    )
    await _strategies.create_index(
        [("original_fragment", "text"), ("evolved_fragment", "text")]
    )
    logger.debug("Strategies 集合索引已就绪")


async def save_strategy(
    pattern_type: str,
    original_fragment: str,
    evolved_fragment: str,
    quality_gain: float,
) -> str:
    """
    将进化后的策略存入 MongoDB。

    参数：
        pattern_type: 模式类型，如 "search_query"、"citation_format"、"chapter_structure"
        original_fragment: 进化前的原始片段（效果较差）
        evolved_fragment: 进化后的优化片段（效果更好）
        quality_gain: 质量提升幅度，如 0.15 表示提升 15%

    返回：
        插入记录的 _id（字符串形式）

    设计说明：
    - 使用 upsert 避免重复存储完全相同的策略
    - 自动记录创建时间，便于后续做时间衰减或过期清理
    """
    now = datetime.now(timezone.utc)

    doc = {
        "pattern_type": pattern_type,
        "original_fragment": original_fragment,
        "evolved_fragment": evolved_fragment,
        "quality_gain": round(quality_gain, 4),
        "created_at": now,
        "updated_at": now,
        "apply_count": 0,
    }

    result = await _strategies.update_one(
        {
            "pattern_type": pattern_type,
            "original_fragment": original_fragment,
            "evolved_fragment": evolved_fragment,
        },
        {"$setOnInsert": doc},
        upsert=True,
    )

    if result.upserted_id:
        logger.info(f"新策略已保存: {pattern_type} (gain={quality_gain:.2%})")
    else:
        logger.debug(f"策略已存在，跳过重复保存: {pattern_type}")

    return str(result.upserted_id) if result.upserted_id else ""


async def find_strategy(
    pattern_type: str,
    query: str,
    min_gain: float = 0.0,
    limit: int = 5,
) -> list[dict]:
    """
    从 MongoDB 查找匹配的策略。

    查找逻辑：
    1. 按 pattern_type 精确过滤
    2. 在 original_fragment 和 evolved_fragment 中做文本匹配
    3. 按 quality_gain 降序排列，返回质量提升最高的策略

    参数：
        pattern_type: 要查找的模式类型
        query: 搜索关键词，用于匹配 original_fragment 或 evolved_fragment
        min_gain: 最低质量提升阈值，低于此值的策略不返回（默认 0.0）
        limit: 最大返回条数（默认 5）

    返回：
        匹配的策略列表，按 quality_gain 降序排列

    错误处理：
        - 无匹配策略 → 返回空列表
        - query 为空 → 按 pattern_type 返回质量最高的策略
    """
    filter_cond: dict = {
        "pattern_type": pattern_type,
        "quality_gain": {"$gte": min_gain},
    }

    if query and query.strip():
        filter_cond["$text"] = {"$search": query}

    cursor = (
        _strategies.find(filter_cond)
        .sort("quality_gain", -1)
        .limit(limit)
    )

    results = await cursor.to_list(length=limit)

    # 批量更新 apply_count（一次数据库调用，避免逐条 await）
    if results:
        operations = [
            UpdateOne({"_id": r["_id"]}, {"$inc": {"apply_count": 1}})
            for r in results
        ]
        await _strategies.bulk_write(operations)

    logger.debug(f"策略查询: {pattern_type} / '{query}' → {len(results)} 条匹配")
    return results