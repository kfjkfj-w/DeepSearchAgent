"""
Refiner 节点 — 章节修复与精炼

职责：根据 Reviewer 的审查意见（hallucination_flags），修复有问题的章节。
输出：修复后的章节内容 + 更新后的引用列表

核心模式：Agentic Tool Loop（工具循环）
- LLM 读取审查意见，定位问题章节，搜索正确信息，修复后提交
- 我们只控制最大轮次（max_rounds）和可用工具列表

与 Worker 的区别：
- Worker 是"写"：从零开始搜索资料撰写章节
- Refiner 是"改"：基于审查意见修复已有章节
"""
import json
from typing import Dict, Any, List
from langchain_core.messages import AIMessage
from app.tools.llm_tool import LLMTool
from app.core.load_prompt import load_prompt
from app.graph.state import ResearchState, ChapterDraft, Citation
from app.core.logger import logger

def submit_refined_chapter() -> dict:
    """
    定义 submit_refined_chapter 工具的 OpenAI function-calling 格式。

    LLM 看到这个 JSON 定义后，会知道：
    1. 有一个工具叫 submit_refined_chapter
    2. 什么时候调用：完成所有修复后
    3. 需要传什么参数：chapter_id + content + citations + fix_summary
    4. 每个参数的结构和约束

    返回的 dict 结构遵循 OpenAI function-calling 规范：
    - type: "function" 表示这是一个可调用的函数
    - function.name: 工具名称，LLM 通过这个名字来调用
    - function.parameters: 参数 schema，LLM 据此生成合法的 JSON 参数

    设计要点：
    - chapter_id: 标识修复的是哪个章节
    - content: 修复后的完整章节内容（Markdown）
    - citations: 更新后的引用列表（可能新增、删除或修改了引用）
    - fix_summary: 简要说明修复了哪些问题，便于追踪
    """
    return {
        "type": "function",
        "function": {
            "name": "submit_refined_chapter",
            "description": (
                "提交修复后的章节内容。当你根据审查意见完成对章节的修复后，"
                "必须调用此工具提交修复后的章节内容和更新后的引用列表。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "chapter_id": {
                        "type": "string",
                        "description": "被修复的章节 ID，如 ch_01。"
                    },
                    "content": {
                        "type": "string",
                        "description": "修复后的完整章节 Markdown 内容。"
                    },
                    "citations": {
                        "type": "array",
                        "description": "更新后的引用列表（可能新增、删除或修改了引用）。",
                        "items": {
                            "type": "object",
                            "properties": {
                                "source_title": {"type": "string", "description": "来源标题"},
                                "source_url": {"type": "string", "description": "来源URL"},
                                "source_doi": {"type": "string", "description": "DOI（如有）"},
                                "authors": {"type": "string", "description": "作者"},
                                "year": {"type": "string", "description": "年份"},
                                "snippet": {"type": "string", "description": "引用的原文片段"}
                            },
                            "required": ["source_title", "snippet"]
                        }
                    },
                    "fix_summary": {
                        "type": "string",
                        "description": "修复摘要，说明修复了哪些问题（如'修复了虚假引用，替换为真实来源'）。"
                    }
                },
                "required": ["chapter_id", "content", "citations", "fix_summary"]
            }
        }
    }

def should_refine(flag: str) -> bool:
    """
    判断是否需要修复该章节。
    """
    if flag == "HIGH":
        return True
    else:
        return False
    
max_rounds = 5  # 每个章节最多修复 5 轮


async def refiner_node(state: ResearchState) -> Dict[str, Any]:
    """
    Refiner 节点入口。

    读取 Reviewer 标记的 HIGH 级别问题，针对性修复对应章节。

    数据流：
    输入：state.hallucination_flags（问题列表）+ state.chapter_drafts（原章节）
    输出：修复后的 chapter_drafts（只有被修复的章节）
    """
    from app.tools.registry import get_registry

    hallucination_flags = state.hallucination_flags

    # 筛选出 HIGH 级别的问题
    high_flags = [f for f in hallucination_flags if f.get("severity") == "HIGH"]

    if not high_flags:
        logger.info("Refiner: 没有 HIGH 级别问题，无需修复")
        return {"messages": [AIMessage(content="Refiner: 无需修复")]}

    logger.info(f"Refiner: 发现 {len(high_flags)} 个 HIGH 级别问题，开始修复")

    # 按 chapter_id 分组，同一个章节可能有多个问题
    flags_by_chapter: Dict[str, List[Dict]] = {}
    for flag in high_flags:
        ch_id = flag["chapter_id"]
        if ch_id not in flags_by_chapter:
            flags_by_chapter[ch_id] = []
        flags_by_chapter[ch_id].append(flag)

    # 建立 chapter_id → ChapterDraft 的索引
    draft_map: Dict[str, ChapterDraft] = {}
    for draft in state.chapter_drafts:
        draft_map[draft.chapter_id] = draft

    # 获取可用工具
    available_tools = [submit_refined_chapter()]
    try:
        registry = await get_registry()
        mcp_tools = registry.get_openai_tools()
        available_tools.extend(mcp_tools)
    except Exception as e:
        logger.warning(f"Refiner: MCP 工具加载失败: {e}")

    llm = LLMTool()
    refined_drafts = []

    # 逐个修复有问题的章节
    for chapter_id, flags in flags_by_chapter.items():
        draft = draft_map.get(chapter_id)
        if not draft:
            logger.warning(f"Refiner: 找不到章节 {chapter_id}，跳过")
            continue

        logger.info(f"Refiner: 修复 [{chapter_id}] {draft.title}，{len(flags)} 个问题")

        # 构建 system prompt，告诉 LLM 要修什么
        system_prompt = load_prompt(
            "refiner_system",
            chapter_title=draft.title,
            chapter_content=draft.content,
            review_flags=flags,
        )

        messages = [{"role": "system", "content": system_prompt}]

        # 工具循环：LLM 搜索正确信息 → 修复 → 提交
        for round_num in range(max_rounds):
            logger.info(f"Refiner [{chapter_id}]: 第 {round_num + 1}/{max_rounds} 轮")

            result = await llm.execute_with_tools(messages, available_tools)

            if not result.success:
                logger.error(f"Refiner [{chapter_id}]: LLM 调用失败 — {result.error}")
                break

            tool_calls = result.metadata.get("tool_calls")

            if not tool_calls:
                messages.append({"role": "assistant", "content": result.content})
                messages.append({
                    "role": "system",
                    "content": f"【提醒】请根据审查意见修复章节，并调用 submit_refined_chapter 提交。"
                })
                continue

            for tool_call in tool_calls:
                func_name = tool_call.function.name
                func_args = tool_call.function.arguments
                tool_call_id = tool_call.id

                messages.append({
                    "role": "assistant",
                    "content": result.content or "",
                    "tool_calls": [{
                        "id": tool_call_id,
                        "type": "function",
                        "function": {"name": func_name, "arguments": func_args}
                    }]
                })

                # === submit_refined_chapter → 提交修复结果 ===
                if func_name == "submit_refined_chapter":
                    try:
                        data = json.loads(func_args)
                        new_citations = []
                        for i, cit in enumerate(data.get("citations", [])):
                            new_citations.append(Citation(
                                citation_id=f"{chapter_id}_cit_{i+1:03d}",
                                source_title=cit.get("source_title", ""),
                                source_url=cit.get("source_url"),
                                source_doi=cit.get("source_doi"),
                                authors=cit.get("authors"),
                                year=cit.get("year"),
                                snippet=cit.get("snippet", ""),
                                chapter_id=chapter_id,
                            ))

                        refined_draft = ChapterDraft(
                            chapter_id=chapter_id,
                            title=draft.title,
                            content=data.get("content", ""),
                            citations=new_citations,
                            word_count=len(data.get("content", "")),
                        )
                        refined_drafts.append(refined_draft)
                        logger.info(f"Refiner [{chapter_id}]: 修复完成 — {data.get('fix_summary', '无摘要')}")
                        break  # 这个章节修完了，跳出内层循环
                    except Exception as e:
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call_id,
                            "content": f"提交失败: {e}，请修正后重新提交"
                        })
                        continue

                # === MCP 工具（search_web 等）===
                tool = registry.get(func_name)
                if tool is None:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": f"工具 '{func_name}' 不存在。"
                    })
                    continue

                try:
                    tool_result = await tool.execute(**json.loads(func_args))
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": tool_result.content
                    })
                except Exception as e:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": f"工具调用失败: {e}"
                    })

    if refined_drafts:
        logger.info(f"Refiner: 共修复 {len(refined_drafts)} 个章节")
        return {
            "chapter_drafts": refined_drafts,  # operator.add 会合并
            "refine_count": state.refine_count + 1,  # 递增修复轮数
            "messages": [AIMessage(content=f"Refiner 修复了 {len(refined_drafts)} 个章节")],
        }

    return {
        "refine_count": state.refine_count + 1,
        "messages": [AIMessage(content="Refiner: 修复失败")],
    }
        

