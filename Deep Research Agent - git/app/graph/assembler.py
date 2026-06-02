"""
Assembler 节点 — 合并所有章节为完整研报

职责：
1. 按 sub_tasks 顺序拼接 chapter_drafts
2. 容错降级：缺失章节输出占位符
3. 用 LLM 生成摘要和过渡段（可选）
"""
from typing import Dict, Any
from langchain_core.messages import AIMessage
from app.tools.llm_tool import LLMTool
from app.core.load_prompt import load_prompt
from app.graph.state import ResearchState, ChapterDraft
from app.core.logger import logger


async def assembler_node(state: ResearchState) -> Dict[str, Any]:
    """
    Assembler 节点入口。

    把 chapter_drafts 按 sub_tasks 顺序拼接为 final_report。
    如果某个章节缺失，插入占位符（容错降级）。
    """
    sub_tasks = state.sub_tasks
    drafts = state.chapter_drafts

    # 建立 chapter_id → draft 的索引
    draft_map: Dict[str, ChapterDraft] = {}
    for draft in drafts:
        draft_map[draft.chapter_id] = draft

    logger.info(f"Assembler: 收到 {len(drafts)} 个章节，预期 {len(sub_tasks)} 个")

    # 按 sub_tasks 顺序拼接
    sections = []
    missing_count = 0
    total_words = 0

    for task in sub_tasks:
        chapter_id = task["chapter_id"]
        title = task["title"]

        draft = draft_map.get(chapter_id)
        if draft:
            sections.append(f"## {title}\n\n{draft.content}")
            total_words += draft.word_count
            logger.info(f"Assembler: [{chapter_id}] {title} — {draft.word_count} 字")
        else:
            sections.append(f"## {title}\n\n> [该章节生成失败：Worker 未返回结果]")
            missing_count += 1
            logger.warning(f"Assembler: [{chapter_id}] {title} — 缺失，使用占位符")

    # 拼接为完整报告
    report_body = "\n\n---\n\n".join(sections)

    # 生成报告头部
    report_header = f"# {state.topic}\n\n"
    report_header += f"> 调研深度：{state.depth} | 语言：{state.language}\n"
    report_header += f"> 章节数：{len(sub_tasks)} | 成功：{len(sub_tasks) - missing_count} | 失败：{missing_count}\n"
    report_header += f"> 总字数：{total_words}\n\n---\n\n"

    final_report = report_header + report_body

    logger.info(f"Assembler: 完成，总字数={total_words}，缺失={missing_count}")

    return {
        "final_report": final_report,
        "messages": [AIMessage(content=f"Assembler 完成：{total_words} 字，{missing_count} 个缺失章节")],
    }
