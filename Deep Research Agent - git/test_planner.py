"""
测试 Planner → Worker 完整流程
运行：python test_planner.py
"""
import asyncio
import uuid
from app.graph.graph_builder import build_graph
from app.tools.registry import get_registry


async def test_planner():
    graph = build_graph()

    initial_state = {
        "topic": "2025年固态电池的商业化进程与核心玩家",
        "research_id": f"res_{uuid.uuid4().hex[:8]}",
        "language": "zh",
        "depth": "comprehensive",  # comprehensive 会生成 5-6 章
    }

    print("=" * 60)
    print(f"主题: {initial_state['topic']}")
    print("=" * 60)

    result = await graph.ainvoke(initial_state)

    # --- Planner 输出 ---
    print("\n--- 大纲 ---")
    print(result.get("outline", "无"))

    print("\n--- 任务工单 ---")
    for task in result.get("sub_tasks", []):
        print(f"  [{task['chapter_id']}] {task['title']}")
        print(f"    搜索词: {task['search_queries']}")
    print()

    # --- Worker 输出（所有章节）---
    drafts = result.get("chapter_drafts", [])
    if drafts:
        print(f"\n--- 共生成 {len(drafts)} 个章节草稿 ---")
        total_words = 0
        total_citations = 0
        for draft in drafts:
            print(f"\n  [{draft.chapter_id}] {draft.title}")
            print(f"    字数: {draft.word_count}，引用: {len(draft.citations)}")
            total_words += draft.word_count
            total_citations += len(draft.citations)
        print(f"\n  总计：{total_words} 字，{total_citations} 条引用")
    else:
        print("\n--- Worker 未生成草稿 ---")

    # --- Assembler 输出 ---
    final_report = result.get("final_report", "")
    if final_report:
        print(f"\n--- 最终研报（前 1000 字）---")
        print(f"{final_report[:1000]}...")
        print(f"\n研报总长度: {len(final_report)} 字符")
    else:
        print("\n--- Assembler 未生成研报 ---")

    # --- Reviewer 输出 ---
    review_notes = result.get("review_notes", "")
    hallucination_flags = result.get("hallucination_flags", [])
    if review_notes:
        print(f"\n--- 审查报告 ---")
        print(f"总评: {review_notes}")
        print(f"问题数: {len(hallucination_flags)}")
        for flag in hallucination_flags:
            print(f"  [{flag.get('severity')}] [{flag.get('chapter_id')}] {flag.get('issue_type')}: {flag.get('description')}")
    else:
        print("\n--- Reviewer 未运行 ---")

    print(f"\n连续错误: {result.get('consecutive_errors', 0)}")

    # 清理 MCP 连接
    registry = await get_registry()
    await registry.cleanup()


if __name__ == "__main__":
    asyncio.run(test_planner())
