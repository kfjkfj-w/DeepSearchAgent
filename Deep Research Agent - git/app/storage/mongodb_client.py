"""
MongoDB 异步存储引擎
基于 Motor 驱动，提供论文元数据、章节切块、评审记录的持久化
"""
from motor.motor_asyncio import AsyncIOMotorClient
from pymongo import UpdateOne
from app.core.logger import logger
from app.storage.schema import PAPERS_SCHEMA, CHUNKS_SCHEMA, REVIEWS_SCHEMA
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
from ..core.config import settings


class MongoDBClient:
    """
    MongoDB 异步存储引擎 — 生产级实现
    负责论文元数据、结构化切块、评审记录的持久化
    """

    def __init__(self):
        self.client = AsyncIOMotorClient(settings.mongo.url)
        self.db = self.client[settings.mongo.db_name]

        self.papers = self.db["papers"]
        self.chunks = self.db["chunks"]
        self.reviews = self.db["reviews"]

    async def initialize(self):
        """异步初始化：创建索引 + Schema 验证"""
        await self._create_indexes()
        await self._apply_schema_validation()
        logger.info(f"MongoDB 已连接: {settings.mongo.url}, 数据库: {settings.mongo.db_name}")

    async def _apply_schema_validation(self):
        """应用 JSON Schema 验证，强制字段类型和必填项"""
        try:
            await self.db.command({
                "collMod": "papers",
                "validator": PAPERS_SCHEMA,
                "validationLevel": "moderate",
                "validationAction": "error"
            })
            logger.debug("Papers 表 Schema 验证已应用")
        except Exception as e:
            if "not found" in str(e).lower():
                await self.db.create_collection("papers", validator=PAPERS_SCHEMA)
                logger.debug("Papers 表 Schema 验证已创建")
            else:
                logger.warning(f"Papers 表 Schema 应用异常: {e}")

        try:
            await self.db.command({
                "collMod": "chunks",
                "validator": CHUNKS_SCHEMA,
                "validationLevel": "moderate",
                "validationAction": "error"
            })
            logger.debug("Chunks 表 Schema 验证已应用")
        except Exception as e:
            if "not found" in str(e).lower():
                await self.db.create_collection("chunks", validator=CHUNKS_SCHEMA)
                logger.debug("Chunks 表 Schema 验证已创建")
            else:
                logger.warning(f"Chunks 表 Schema 应用异常: {e}")

        try:
            await self.db.command({
                "collMod": "reviews",
                "validator": REVIEWS_SCHEMA,
                "validationLevel": "moderate",
                "validationAction": "error"
            })
            logger.debug("Reviews 表 Schema 验证已应用")
        except Exception as e:
            if "not found" in str(e).lower():
                await self.db.create_collection("reviews", validator=REVIEWS_SCHEMA)
                logger.debug("Reviews 表 Schema 验证已创建")
            else:
                logger.warning(f"Reviews 表 Schema 应用异常: {e}")

    async def _create_indexes(self):
        """创建索引，保障检索性能"""
        try:
            # ==========================================
            # Papers 表 (论文档案：低频写，高频读)
            # ==========================================
            await self.papers.create_index(
                [("paper_id", 1), ("version", 1)],
                unique=True,
                partialFilterExpression={"is_deleted": False}
            )
            # 仅保留状态索引，用于 Supervisor 轮询“待处理”的任务队列
            await self.papers.create_index([("status", 1)]) # 状态
            
            # 会议和领域通常用于后台报表或大盘统计，如果 MVP 阶段不做大盘，这两个都可以先注释掉
            await self.papers.create_index([("conference", 1)]) # 会议名称
            await self.papers.create_index([("research_area", 1)]) # 研究领域   

            # ==========================================
            # Chunks 表 (只读切块：批量写一次，极高频读)
            # ==========================================
            await self.chunks.create_index(
                [("paper_id", 1), ("version", 1), ("chunk_id", 1)],
                unique=True
            )
            # 核心查询：Agent 提取指定章节（如: paper_X 的 Method 部分）
            await self.chunks.create_index([("paper_id", 1), ("version", 1), ("section_name", 1)])
            
            # ==========================================
            # Reviews 表 (状态与结果：极高频写，高并发更新)
            await self.reviews.create_index([("paper_id", 1), ("version", 1)])
            
            # 核心查询：涵盖了查整篇论文、查特定轮次的评审记录
            await self.reviews.create_index([("paper_id", 1), ("version", 1), ("review_round", 1)])
            
            # 核心查询：按时间排序拉取评审记录，生成最终 Markdown 报告
            await self.reviews.create_index([("paper_id", 1), ("version", 1), ("created_at", 1)])
            
            # 人工介入队列查询：全局扫描哪些任务挂起需要导师来点 yes/no
            await self.reviews.create_index([("needs_human_review", 1), ("status", 1)]) # 人工介入状态

            # 任务范围索引：明确区分章节级任务(chunk)和全局级任务(global)
            await self.reviews.create_index([("task_scope", 1)])  

            logger.debug("MongoDB 索引创建完成")
        except Exception as e:
            logger.error(f"MongoDB 索引创建失败: {e}")

    # ==================== Papers 表操作 ====================

    async def upsert_paper_meta(self, paper_id: str, version: int, metadata: Dict[str, Any]):
        """存入或更新论文元信息"""
        now = datetime.now(timezone.utc)
        data = {
            "paper_id": paper_id,
            "version": version,
            "updated_at": now,
            **metadata
        }
        await self.papers.update_one(
            {"paper_id": paper_id, "version": version},
            {"$set": data, "$setOnInsert": {"created_at": now, "is_deleted": False}},
            upsert=True
        )
        logger.debug(f"论文元信息已更新: {paper_id} v{version}")

    async def get_paper_meta(self, paper_id: str, version: int = 1) -> Optional[Dict]:
        """获取论文元信息"""
        return await self.papers.find_one({
            "paper_id": paper_id,
            "version": version,
            "is_deleted": False
        })

    async def get_latest_version(self, paper_id: str) -> int:
        """获取论文最新版本号"""
        result = await self.papers.find_one(
            {"paper_id": paper_id, "is_deleted": False},
            sort=[("version", -1)]
        )
        return result["version"] if result else 0

    async def update_paper_status(self, paper_id: str, version: int, status: str):
        """更新论文评审状态"""
        await self.papers.update_one(
            {"paper_id": paper_id, "version": version},
            {"$set": {"status": status, "updated_at": datetime.now(timezone.utc)}}
        )

    async def update_paper_progress(self, paper_id: str, version: int, progress: float):
        """更新论文评审进度 (0.0 - 1.0)"""
        await self.papers.update_one(
            {"paper_id": paper_id, "version": version},
            {"$set": {"progress": progress, "updated_at": datetime.now(timezone.utc)}}
        )

    async def delete_paper(self, paper_id: str, version: Optional[int] = None, deleted_by: str = None):
        """软删除论文"""
        query = {"paper_id": paper_id, "is_deleted": False}
        if version is not None:
            query["version"] = version

        await self.papers.update_many(
            query,
            {"$set": {
                "is_deleted": True,
                "deleted_at": datetime.now(timezone.utc),
                "deleted_by": deleted_by
            }}
        )
        logger.info(f"论文已软删除: {paper_id} v{version or 'all'}")

    async def restore_paper(self, paper_id: str, version: Optional[int] = None):
        """恢复已删除的论文"""
        query = {"paper_id": paper_id, "is_deleted": True}
        if version is not None:
            query["version"] = version

        await self.papers.update_many(
            query,
            {"$set": {"is_deleted": False, "deleted_at": None}}
        )

    async def list_papers(self, status: Optional[str] = None, conference: Optional[str] = None,
                          research_area: Optional[str] = None, limit: int = 50, skip: int = 0) -> List[Dict]:
        """分页查询论文列表"""
        query = {"is_deleted": False}
        if status:
            query["status"] = status
        if conference:
            query["conference"] = conference
        if research_area:
            query["research_area"] = research_area

        cursor = self.papers.find(query).sort("updated_at", -1).skip(skip).limit(limit)
        return await cursor.to_list(length=limit)

    # ==================== Chunks 表操作（只读） ====================

    async def save_chunks(self, paper_id: str, version: int, chunks: List[Dict[str, Any]]):
        """批量存入章节切块 (Bulk Write 性能优化版)"""
        if not chunks:
            return

        now = datetime.now(timezone.utc)
        operations = []

        for chunk in chunks:
            chunk["paper_id"] = paper_id
            chunk["version"] = version
            chunk["created_at"] = now
            chunk["is_deleted"] = False

            operations.append(
                UpdateOne(
                    {"paper_id": paper_id, "version": version, "chunk_id": chunk["chunk_id"]},
                    {"$set": chunk},
                    upsert=True
                )
            )

        result = await self.chunks.bulk_write(operations)
        logger.info(f"Paper {paper_id} v{version}: {len(chunks)} 个切块已批量存入 (Upserted: {result.upserted_count}, Modified: {result.modified_count})")

    async def get_chunk(self, paper_id: str, version: int, chunk_id: str) -> Optional[Dict]:
        """获取单个切块"""
        return await self.chunks.find_one({
            "paper_id": paper_id,
            "version": version,
            "chunk_id": chunk_id,
            "is_deleted": False
        })

    async def get_paper_chunks(self, paper_id: str, version: int = 1) -> List[Dict]:
        """获取论文的所有切块"""
        cursor = self.chunks.find({
            "paper_id": paper_id,
            "version": version,
            "is_deleted": False
        }).sort("chunk_id", 1)
        return await cursor.to_list(length=None)

    async def get_chunks_with_figures(self, paper_id: str, version: int = 1) -> List[Dict]:
        """获取包含图片的切块"""
        cursor = self.chunks.find({
            "paper_id": paper_id,
            "version": version,
            "has_figures": True,
            "is_deleted": False
        })
        return await cursor.to_list(length=None)

    async def get_chunks_with_references(self, paper_id: str, version: int = 1) -> List[Dict]:
        """获取包含参考文献引用的切块"""
        cursor = self.chunks.find({
            "paper_id": paper_id,
            "version": version,
            "reference_ids": {"$exists": True, "$ne": []},
            "is_deleted": False
        })
        return await cursor.to_list(length=None)

    async def count_chunks(self, paper_id: str, version: int = 1) -> int:
        """统计切块数量"""
        return await self.chunks.count_documents({
            "paper_id": paper_id,
            "version": version,
            "is_deleted": False
        })

    # ==================== Reviews 表操作 ====================

    async def save_review(self, review: Dict[str, Any]):
        """保存单条评审记录 (幂等性优化版)"""
        now = datetime.now(timezone.utc)
        review["updated_at"] = now
        review["is_deleted"] = False

        review_id = review.get("review_id")
        if not review_id:
            raise ValueError("Review record must have a 'review_id'")

        await self.reviews.update_one(
            {"review_id": review_id},
            {
                "$set": review,
                "$setOnInsert": {"created_at": now}
            },
            upsert=True
        )
        logger.debug(f"评审记录已保存/更新: {review_id}")

    async def update_review(self, review_id: str, updates: Dict[str, Any]):
        """更新评审记录"""
        updates["updated_at"] = datetime.now(timezone.utc)
        await self.reviews.update_one(
            {"review_id": review_id},
            {"$set": updates}
        )

    async def get_review(self, review_id: str) -> Optional[Dict]:
        """获取单条评审记录"""
        return await self.reviews.find_one({
            "review_id": review_id,
            "is_deleted": False
        })

    async def get_paper_reviews(self, paper_id: str, version: int = 1,
                                review_round: Optional[int] = None,
                                reviewer_type: Optional[str] = None) -> List[Dict]:
        """获取论文的评审记录"""
        query = {
            "paper_id": paper_id,
            "version": version,
            "is_deleted": False
        }
        if review_round is not None:
            query["review_round"] = review_round
        if reviewer_type:
            query["reviewer_type"] = reviewer_type

        cursor = self.reviews.find(query).sort("created_at", 1)
        return await cursor.to_list(length=None)

    async def get_chunk_reviews(self, paper_id: str, version: int, chunk_id: str) -> List[Dict]:
        """获取某章节的所有评审记录"""
        cursor = self.reviews.find({
            "paper_id": paper_id,
            "version": version,
            "chunk_ids": chunk_id,
            "is_deleted": False
        }).sort("created_at", 1)
        return await cursor.to_list(length=None)

    async def get_reviews_needing_human(self, paper_id: str, version: int = 1) -> List[Dict]:
        """获取需要人工复核的评审记录"""
        cursor = self.reviews.find({
            "paper_id": paper_id,
            "version": version,
            "needs_human_review": True,
            "human_decision": None,
            "is_deleted": False
        })
        return await cursor.to_list(length=None)

    async def get_escalated_reviews(self, paper_id: str, version: int = 1) -> List[Dict]:
        """获取已升级给人工的评审记录"""
        cursor = self.reviews.find({
            "paper_id": paper_id,
            "version": version,
            "escalated_to_human": True,
            "is_deleted": False
        })
        return await cursor.to_list(length=None)

    async def delete_review(self, review_id: str):
        """软删除评审记录"""
        await self.reviews.update_one(
            {"review_id": review_id},
            {"$set": {"is_deleted": True, "updated_at": datetime.now(timezone.utc)}}
        )

    # ==================== 聚合查询 ====================

    async def get_chunk_review_status(self, paper_id: str, version: int, chunk_id: str) -> Dict[str, Any]:
        """获取某章节的各类型评审状态"""
        pipeline = [
            {"$match": {
                "paper_id": paper_id,
                "version": version,
                "chunk_ids": chunk_id,
                "is_deleted": False
            }},
            {"$group": {
                "_id": "$reviewer_type",
                "status": {"$last": "$status"},
                "score": {"$last": "$overall_score"},
                "issue_count": {"$sum": {"$size": "$issues"}}
            }}
        ]
        results = await self.reviews.aggregate(pipeline).to_list(length=None)
        return {r["_id"]: {"status": r["status"], "score": r["score"], "issue_count": r["issue_count"]}
                for r in results}

    async def calculate_progress(self, paper_id: str, version: int, total_chunks: int) -> float:
        """
        计算论文评审进度

        进度由两部分组成：
        1. 章节级任务（70%）：format_check、logic_check 等，每个 chunk 都要评审
        2. 全局级任务（30%）：reference_check（参考文献检查）、overall_review（总体评价），
           这两个任务针对整篇论文，不绑定具体 chunk

        通过 task_scope 字段明确区分任务类型，不依赖 chunk_ids 是否为空来推断
        """
        if total_chunks == 0:
            return 0.0

        # 第一部分：章节级任务进度
        # task_scope = "chunk" 的任务，找出有多少个 chunk 已经被评审过了
        completed_chunk_ids = await self.reviews.distinct("chunk_ids", {
            "paper_id": paper_id,
            "version": version,
            "task_scope": "chunk",
            "status": "completed",
            "chunk_ids": {"$ne": [], "$ne": None}
        })
        chunk_progress = len(completed_chunk_ids) / total_chunks

        # 第二部分：全局级任务进度
        # task_scope = "global" 的任务，统计完成了几个
        completed_global_count = await self.reviews.count_documents({
            "paper_id": paper_id,
            "version": version,
            "task_scope": "global",
            "status": "completed",
            "is_deleted": False
        })
        # 全局任务固定 2 个：reference_check + overall_review
        total_global_tasks = 2
        global_progress = completed_global_count / total_global_tasks

        # 加权计算：章节 70% + 全局 30%
        return round(chunk_progress * 0.7 + global_progress * 0.3, 4)

    async def get_review_stats(self, paper_id: str, version: int = 1) -> List[Dict]:
        """获取评审统计信息"""
        pipeline = [
            {"$match": {
                "paper_id": paper_id,
                "version": version,
                "is_deleted": False
            }},
            {"$group": {
                "_id": "$reviewer_type",
                "avg_score": {"$avg": "$overall_score"},
                "total_issues": {"$sum": {"$size": "$issues"}},
                "review_count": {"$sum": 1}
            }}
        ]
        return await self.reviews.aggregate(pipeline).to_list(length=None)

    async def get_version_history(self, paper_id: str) -> List[Dict]:
        """获取论文的版本历史"""
        cursor = self.papers.find(
            {"paper_id": paper_id, "is_deleted": False},
            {"paper_id": 1, "version": 1, "status": 1, "created_at": 1, "token_count": 1, "total_chunks": 1}
        ).sort("version", 1)
        return await cursor.to_list(length=None)
