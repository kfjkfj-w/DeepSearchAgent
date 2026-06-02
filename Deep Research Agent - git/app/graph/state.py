"""
Deep Research Agent — LangGraph 核心状态定义

State 是整个研报工厂的"白板"，所有 Agent 都在这块白板上读写数据。
字段设置完全由工作流中数据的流向决定。

关键设计：
1. Annotated + operator.add：防止并行 Worker 覆盖 chapter_drafts 和 all_citations
2. add_messages：LangGraph 原生消息 Reducer
3. 所有集合类型必须用 default_factory，不能用 default=[]（共享引用陷阱）
"""
import operator
from pydantic import BaseModel, Field
from typing import List, Optional, Annotated, Dict, Any
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class Citation(BaseModel):
    """单条引用记录 — 追踪来源，支持跨 Worker 去重"""
    citation_id: str = Field(description="引用 ID，如 cit_001")
    source_title: str = Field(description="来源标题")
    source_url: Optional[str] = Field(None, description="来源 URL")
    source_doi: Optional[str] = Field(None, description="DOI")
    authors: Optional[str] = Field(None, description="作者")
    year: Optional[str] = Field(None, description="年份")
    snippet: str = Field(description="引用原文片段")
    chapter_id: str = Field(description="来自哪个章节")
    verification_status: str = Field(default="pending", description="验证状态: pending / verified / failed")
    quality_score: float = Field(default=0.0, description="质量评分 0.0-1.0")


class ChapterDraft(BaseModel):
    """单个章节的草稿 — Worker 的输出"""
    chapter_id: str = Field(description="章节 ID，如 ch_01")
    title: str = Field(description="章节标题")
    content: str = Field(description="章节内容（Markdown）")
    citations: List[Citation] = Field(default_factory=list, description="本章引用")
    word_count: int = Field(default=0, description="字数")
    search_queries_used: List[str] = Field(default_factory=list, description="用过的搜索词，供 Hermes 追踪")


class ResearchState(BaseModel):
    """
    Deep Research Agent 核心状态

    数据流：用户输入 → Planner(写outline/sub_tasks) → Worker(写chapter_drafts/all_citations)
            → Assembler(写final_report) → Reviewer(写review_notes/hallucination_flags)
    """

    # === 1. 用户输入（Planner 读取）===
    '''
    用户说："帮我调研固态电池商业化"
         ↓
    topic = "固态电池商业化"     ← 用户输入，Planner 要读
    research_id = "res_abc123"  ← 用于关联 MongoDB 存储
    language = "zh"             ← Planner 据此决定用中文还是英文搜索
    depth = "comprehensive"       ← Planner 据此决定是否详细
       '''
    topic: str = Field(description="研究主题")
    research_id: str = Field(description="唯一标识，关联 MongoDB")
    language: str = Field(default="zh", description="语言: zh / en")
    depth: str = Field(default="comprehensive", description="深度: brief / standard / comprehensive")

    # === 2. Planner 输出（Worker 读取）===
    '''
    Planner 输出：
    outline = "## 第一章 技术原理\n## 第二章 核心玩家\n## 第三章 市场前景"
    sub_tasks = [
        {chapter_id: "ch_01", title: "技术原理", search_queries: ["固态电池 工作原理"]},
        {chapter_id: "ch_02", title: "核心玩家", search_queries: ["Toyota solid state battery"]},
        ...
    ]
    '''
    outline: Optional[str] = Field(default=None, description="研报大纲（Markdown）")
    sub_tasks: List[Dict[str, Any]] = Field(default_factory=list, description="章节任务工单")

    # === 3. Worker 输出（Reviewer 读取）— 必须用 operator.add 防并发覆盖 ===
    '''
    Worker_1 返回 → chapter_drafts = [ChapterDraft(ch_01, "固态电池的原理是...")]
    Worker_2 返回 → chapter_drafts = [ChapterDraft(ch_02, "丰田是领军者...")]
    Worker_3 返回 → chapter_drafts = [ChapterDraft(ch_03, "市场规模预计...")]

    同时每个 Worker 带回自己的引用：
    Worker_1 → all_citations = [Citation("Nature 2024...", doi="10.xxx")]
    Worker_2 → all_citations = [Citation("Toyota Press...", url="...")]
    '''
    chapter_drafts: Annotated[List[ChapterDraft], operator.add] = Field(
        default_factory=list, description="各 Worker 返回的章节草稿，自动拼接"
    )
    all_citations: Annotated[List[Citation], operator.add] = Field(
        default_factory=list, description="所有引用，自动拼接"
    )

    # === 4. Reviewer 输出（Assembler/Refiner 读取）===
    '''
    Reviewer 读取 chapter_drafts + all_citations
    ↓
    输出：
        review_notes = "第二章和第三章关于量产时间的说法矛盾"
        hallucination_flags = [{chapter: "ch_02", issue: "引用的DOI不存在"}]
    '''
    review_notes: Optional[str] = Field(default=None, description="审查意见")
    hallucination_flags: List[Dict[str, Any]] = Field(
        default_factory=list, description="幻觉标记"
    )

    # === 5. 最终输出 ===
    '''
    Assembler 读取 chapter_drafts + outline + all_citations
    ↓
    输出：
        final_report = "# 固态电池商业化研报\n## 第一章..."
    '''
    final_report: Optional[str] = Field(default=None, description="最终研报（Markdown）")

    # === 6. 流控（贯穿全程的防御机制）===
    messages: Annotated[List[BaseMessage], add_messages] = Field(
        default_factory=list, description="消息历史"
    )
    token_usage: int = Field(default=0, description="累计 token 消耗")
    consecutive_errors: int = Field(default=0, description="连续失败次数")
    refine_count: int = Field(default=0, description="Refiner 已修复轮数，防死循环")
    compacted_summary: Optional[str] = Field(default=None, description="压缩后的摘要")

    # === 7. 记忆 ===
    '''
    user_preferences    → 用户说"我要 APA 格式"，下次自动应用
    search_strategy_log → 记录搜索词进化历史，Hermes 用
    project_facts       → Worker_1 说"2027量产"，Worker_2 要看到，不能说"2030量产"
    '''
    user_preferences: Dict[str, Any] = Field(default_factory=dict, description="用户偏好")
    search_strategy_log: List[Dict[str, Any]] = Field(
        default_factory=list, description="搜索策略进化日志"
    )

    # === 8. 跨 Worker 共享事实 ===
    project_facts: Dict[str, Any] = Field(
        default_factory=dict, description="共享事实字典，防逻辑矛盾"
    )
