"""
Session Facts — 项目级共享事实字典

职责：在同一个研究项目的多个 Worker 之间共享已确认的事实，避免重复搜索和矛盾。

和 User Preferences 的区别：
- User Preferences：用户说"我要 APA 格式" → 存一次，永远生效
- Session Facts：Worker_1 说"2027年量产" → 存进去，Worker_2/3/4/5 都能看到

数据流：
1. Worker 搜索到关键事实 → save_fact() 存入 MongoDB
2. 其他 Worker 启动时 → get_facts() 读取所有已确认事实
3. Worker 批量同步 → merge_facts() 一次性合并多个事实

冲突策略：
- 同一个 research_id + fact_key 只保留置信度最高的版本
- 新事实置信度更高 → 覆盖旧事实
- 新事实置信度更低 → 保留旧事实（不降级）
"""
from motor.motor_asyncio import AsyncIOMotorClient
from datetime import datetime, timezone
from typing import Optional
from app.core.config import settings
from app.core.logger import logger


_client = AsyncIOMotorClient(settings.mongo.url)
_db = _client[settings.mongo.db_name]
_facts = _db["session_facts"]


async def ensure_index():
    """
    确保 session_facts 集合的索引已创建。

    索引设计说明：
    - research_id + fact_key 复合唯一索引：保证每个研究项目内的事实 key 唯一
    - research_id 单字段索引：快速查询某个研究项目的所有事实
    """
    await _facts.create_index(
        [("research_id", 1), ("fact_key", 1)],
        unique=True
    )
    await _facts.create_index([("research_id", 1)])
    logger.debug("Session facts 集合索引已就绪")


async def save_fact(
    research_id: str,
    fact_key: str,
    fact_value: str,
    source_chapter: str,
    confidence: float,
) -> bool:
    """
    Worker 写入一个事实到共享字典。

    参数：
        research_id: 研究项目 ID，关联同一个研究任务的所有 Worker
        fact_key: 事实的 key，如 "量产时间"、"能量密度"
        fact_value: 事实的 value，如 "2027年"、"500Wh/kg"
        source_chapter: 来源章节 ID，如 "ch_02"，便于追溯
        confidence: 置信度 0.0-1.0，1.0 表示完全确认

    返回：
        True 表示写入成功，False 表示写入失败

    冲突策略：
    - 同一个 research_id + fact_key 已存在时：
      - 新置信度 > 旧置信度 → 覆盖（更可靠的来源）
      - 新置信度 <= 旧置信度 → 保留旧值（不降级）
    - 这样设计确保高置信度的事实不会被低置信度的后续写入污染
    """
    if not all([research_id, fact_key, fact_value]):
        logger.warning(f"save_fact 失败: 参数不完整 (research_id={research_id}, fact_key={fact_key})")
        return False

    confidence = max(0.0, min(1.0, confidence))

    try:
        now = datetime.now(timezone.utc)

        # 先查旧文档，判断置信度
        existing = await _facts.find_one({
            "research_id": research_id,
            "fact_key": fact_key,
        })

        if existing and existing.get("confidence", 0) >= confidence:
            logger.debug(
                f"事实已存在且置信度更高，跳过: {research_id}/{fact_key} "
                f"(现有={existing['confidence']}, 新={confidence})"
            )
            return True

        # 新置信度更高或不存在 → 写入/覆盖
        await _facts.update_one(
            {"research_id": research_id, "fact_key": fact_key},
            {
                "$set": {
                    "fact_value": fact_value,
                    "source_chapter": source_chapter,
                    "confidence": confidence,
                    "updated_at": now,
                },
                "$setOnInsert": {
                    "created_at": now,
                },
            },
            upsert=True,
        )

        logger.info(
            f"事实已保存: {research_id}/{fact_key} = {fact_value} "
            f"(来源={source_chapter}, 置信度={confidence})"
        )
        return True

    except Exception as e:
        logger.error(f"保存事实失败: {research_id}/{fact_key} — {e}")
        return False


async def get_facts(research_id: str) -> dict:
    """
    读取某个研究项目的所有已确认事实。

    参数：
        research_id: 研究项目 ID

    返回：
        事实字典，格式为 {fact_key: fact_value, ...}
        如 {"量产时间": "2027年", "能量密度": "500Wh/kg"}
        如果研究项目不存在，返回空字典 {}

    设计说明：
    - 返回扁平的 key-value 字典，Worker 可以直接用 facts["量产时间"] 读取
    - 不暴露 confidence、source_chapter 等内部字段（如需完整信息，直接查 MongoDB）
    """
    if not research_id:
        return {}

    try:
        cursor = _facts.find(
            {"research_id": research_id},
            {"_id": 0, "fact_key": 1, "fact_value": 1}
        )
        results = await cursor.to_list(length=None)

        facts = {doc["fact_key"]: doc["fact_value"] for doc in results}
        logger.debug(f"事实已加载: {research_id} → {len(facts)} 条")
        return facts

    except Exception as e:
        logger.error(f"读取事实失败: {research_id} — {e}")
        return {}


async def merge_facts(research_id: str, new_facts: list[dict]) -> int:
    """
    批量合并新事实（用于 Worker 启动时同步）。

    参数：
        research_id: 研究项目 ID
        new_facts: 新事实列表，每个元素格式：
            {
                "fact_key": "量产时间",
                "fact_value": "2027年",
                "source_chapter": "ch_02",
                "confidence": 0.8
            }

    返回：
        实际写入/更新的事实数量（跳过的不计数）

    设计说明：
    - 批量操作，内部逐条调用 save_fact 的冲突策略
    - 返回计数便于调用方确认同步结果
    - 适用于 Worker 启动时从其他 Worker 同步已发现的事实
    """
    if not research_id or not new_facts:
        return 0

    count = 0
    for fact in new_facts:
        try:
            ok = await save_fact(
                research_id=research_id,
                fact_key=fact["fact_key"],
                fact_value=fact["fact_value"],
                source_chapter=fact.get("source_chapter", "unknown"),
                confidence=fact.get("confidence", 0.5),
            )
            if ok:
                count += 1
        except Exception as e:
            logger.warning(f"合并事实失败: {fact.get('fact_key')} — {e}")

    logger.info(f"事实合并完成: {research_id} → {count}/{len(new_facts)} 条")
    return count