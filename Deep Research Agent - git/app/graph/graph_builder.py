"""
Graph Builder — 构建 LangGraph 状态机

Phase 3：Planner → QueryEvolver → [Send Worker×N] → Assembler → Reviewer → should_refine? → [Refiner | END]

数据流：
1. Planner 生成 N 个 sub_tasks
2. QueryEvolver 用 Hermes 引擎进化所有搜索词（去重后逐个优化）
3. route_to_workers 为每个 sub_task 创建 Send("worker", task_data)
4. N 个 Worker 并行执行，各自返回 chapter_draft
5. operator.add reducer 自动合并所有 draft 到 chapter_drafts 列表
6. Assembler 按顺序拼接为 final_report
7. Reviewer 交叉验证，输出 review_notes + hallucination_flags
8. should_refine 判断：有 HIGH 问题 → Refiner → Reviewer（再次检查），无 → END
"""
from typing import List
from langgraph.graph import StateGraph, END
from langgraph.types import Send
from .state import ResearchState
from .planner import planner_node
from .query_evolver import query_evolver_node
from .worker import worker_node
from .assembler import assembler_node
from .reviewer import reviewer_node
from .refiner import refiner_node

MAX_REFINE_RETRIES = 2  # 最多修复 2 轮，防止死循环


def route_to_workers(state: ResearchState) -> List[Send]:
    """
    条件边路由函数：把每个 sub_task 发射给一个并行 Worker。

    返回 List[Send]，每个 Send 包含：
    - 第一个参数：目标节点名（"worker"）
    - 第二个参数：该 Worker 需要的数据（单个 sub_task + 元信息）

    LangGraph 拿到这个列表后，会为每个 Send 创建一个独立的 Worker 执行。
    """
    sends = []
    for task in state.sub_tasks:
        sends.append(Send("worker", {
            "chapter_id": task["chapter_id"],
            "title": task["title"],
            "description": task["description"],
            "search_queries": task.get("search_queries", []),
            "language": state.language,
            "compacted_summary": state.compacted_summary,
        }))
    return sends


def should_refine(state: ResearchState) -> str:
    """
    条件边路由函数：Reviewer 之后，判断是否需要 Refiner。

    返回值：
    - "refiner"：有 HIGH 级别问题且未超过重试次数 → 去 Refiner
    - "__end__"：无 HIGH 问题或已超过重试次数 → 结束

    防死循环机制：
    - state.refine_count 记录已修复轮数
    - 超过 MAX_REFINE_RETRIES 则强制结束
    """
    high_flags = [f for f in state.hallucination_flags if f.get("severity") == "HIGH"]

    if not high_flags:
        return END

    if state.refine_count >= MAX_REFINE_RETRIES:
        return END

    return "refiner"


def build_graph():
    """
    Phase 3 完整工作流：Planner → QueryEvolver → [Send Worker×N] → Assembler → Reviewer → Refiner（可选）→ END

    Hermes 搜索词进化：
    - Planner 生成 sub_tasks 后，QueryEvolver 对每个搜索词调用 Hermes evolve_query()
    - 进化结果自动保存到 MongoDB strategies 集合，下次复用
    - 进化后的搜索词传递给 Worker，提升搜索效率和质量

    Review → Refine 自纠错循环：
    - Reviewer 检查研报，标记问题
    - 如果有 HIGH 级别问题，Refiner 修复对应章节
    - 修复后回到 Reviewer 再次检查
    - 最多重试 MAX_REFINE_RETRIES 次，防止死循环
    """
    workflow = StateGraph(ResearchState)

    # 注册节点
    workflow.add_node("planner", planner_node)
    workflow.add_node("query_evolver", query_evolver_node)
    workflow.add_node("worker", worker_node)
    workflow.add_node("assembler", assembler_node)
    workflow.add_node("reviewer", reviewer_node)
    workflow.add_node("refiner", refiner_node)

    # 连线
    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "query_evolver")                    # Planner → Hermes 进化
    workflow.add_conditional_edges("query_evolver", route_to_workers) # Hermes → 并行 Worker
    workflow.add_edge("worker", "assembler")                         # Worker → Assembler
    workflow.add_edge("assembler", "reviewer")                       # Assembler → Reviewer
    workflow.add_conditional_edges("reviewer", should_refine)        # Reviewer → [Refiner | END]
    workflow.add_edge("refiner", "reviewer")                         # Refiner → Reviewer（再次检查）

    return workflow.compile()
