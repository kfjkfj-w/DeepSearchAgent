"""
API 请求/响应模型 — Pydantic Schema

定义 HTTP 接口的数据结构，FastAPI 自动用这些模型做参数校验和文档生成。
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any


# === 请求模型 ===

class ResearchRequest(BaseModel):
    """启动研究任务的请求体"""
    topic: str = Field(..., description="研究主题", min_length=2, max_length=200)
    language: str = Field(default="zh", description="输出语言: zh / en")
    depth: str = Field(default="comprehensive", description="深度: brief / standard / comprehensive")
    user_id: Optional[str] = Field(default=None, description="用户 ID（可选，用于加载偏好）")


# === 响应模型 ===

class ResearchResponse(BaseModel):
    """启动研究任务的响应"""
    research_id: str = Field(..., description="研究任务 ID，用于订阅 SSE 事件流")
    status: str = Field(default="started", description="任务状态")


class SSEEvent(BaseModel):
    """SSE 事件结构"""
    event: str = Field(..., description="事件类型: planner_done / worker_progress / worker_done / assembler_done / reviewer_done / error")
    data: Dict[str, Any] = Field(..., description="事件数据")


class ReportResponse(BaseModel):
    """研报响应"""
    research_id: str
    topic: str
    final_report: Optional[str] = None
    review_notes: Optional[str] = None
    hallucination_flags: List[Dict[str, Any]] = Field(default_factory=list)
    chapter_count: int = 0
    total_words: int = 0
    total_citations: int = 0
    status: str = "completed"
