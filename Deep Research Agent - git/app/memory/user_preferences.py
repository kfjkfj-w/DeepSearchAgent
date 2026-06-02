"""
用户偏好存储 — Claude Code 风格的用户记忆模块

职责：持久化用户的个性化偏好设置，确保跨会话的体验一致性。

数据流：
1. 用户首次使用时设置偏好 → save_preferences() 存入 MongoDB
2. 后续会话启动时 → get_preferences() 从 MongoDB 读取
3. 用户修改偏好 → save_preferences() 覆盖更新

与 MongoDB 的关系：
- 复用 app/storage/mongodb_client.py 的数据库连接配置
- 使用独立的 "user_preferences" 集合
"""
from motor.motor_asyncio import AsyncIOMotorClient
from datetime import datetime, timezone
from typing import Optional
from app.core.config import settings
from app.core.logger import logger


_client = AsyncIOMotorClient(settings.mongo.url)
_db = _client[settings.mongo.db_name]
_preferences = _db["user_preferences"]


async def ensure_index():
    """
    确保 user_preferences 集合的索引已创建。

    索引设计说明：
    - user_id 唯一索引：每个用户只有一条偏好记录，upsert 依赖此索引防重复
    """
    await _preferences.create_index("user_id", unique=True)
    logger.debug("User preferences 集合索引已就绪")


async def get_preferences(user_id: str) -> dict:
    """
    从 MongoDB 读取用户偏好。

    参数：
        user_id: 用户唯一标识

    返回：
        用户偏好字典，结构为 {"citation_format": "...", "language": "...", ...}
        如果用户不存在，返回空字典 {}

    设计说明：
    - 不抛出异常，用户不存在时返回空字典，调用方无需 try/except
    - 只返回 preferences 子字段，不暴露 _id、updated_at 等内部字段
    """
    if not user_id:
        return {}

    try:
        doc = await _preferences.find_one(
            {"user_id": user_id},
            {"_id": 0, "preferences": 1}
        )
        if doc and "preferences" in doc:
            logger.debug(f"用户偏好已加载: {user_id}")
            return doc["preferences"]
        return {}
    except Exception as e:
        logger.error(f"读取用户偏好失败: {user_id} — {e}")
        return {}


async def save_preferences(user_id: str, preferences: dict) -> bool:
    """
    保存用户偏好到 MongoDB。

    参数：
        user_id: 用户唯一标识
        preferences: 用户偏好字典，如 {"citation_format": "APA", "language": "zh"}

    返回：
        True 表示保存成功，False 表示保存失败

    设计说明：
    - 使用 upsert（存在则更新，不存在则插入），无需先查是否存在
    - 全量覆盖：传入的 preferences 会完全替换旧的偏好，而非合并
    - 自动记录 updated_at 时间戳
    """
    if not user_id:
        logger.warning("save_preferences 失败: user_id 为空")
        return False

    if not isinstance(preferences, dict):
        logger.warning(f"save_preferences 失败: preferences 必须是 dict，收到 {type(preferences).__name__}")
        return False

    try:
        now = datetime.now(timezone.utc)
        await _preferences.update_one(
            {"user_id": user_id},
            {
                "$set": {
                    "preferences": preferences,
                    "updated_at": now,
                }
            },
            upsert=True,
        )
        logger.info(f"用户偏好已保存: {user_id}")
        return True
    except Exception as e:
        logger.error(f"保存用户偏好失败: {user_id} — {e}")
        return False