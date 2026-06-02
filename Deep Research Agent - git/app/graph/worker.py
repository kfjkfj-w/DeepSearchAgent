"""
Worker 节点 — 章节调研与撰写
职责：拿到一个 sub_task，循环调用搜索工具收集资料，写出一个章节，提交结果

核心模式：Agentic Tool Loop（工具循环）
- LLM 自己决定搜什么、搜几轮、什么时候写完提交
- 我们只控制最大轮次（max_rounds）和工具列表
"""
import json
from typing import Dict, Any, List
from langchain_core.messages import AIMessage
from app.tools.llm_tool import LLMTool
from app.core.load_prompt import load_prompt
from app.graph.state import ResearchState, ChapterDraft, Citation
from app.core.logger import logger


# ============================================================
# 1. submit_chapter 工具定义
#    告诉 LLM："你写完章节后，必须调这个工具提交，不要在纯文本里输出"
# ============================================================

def create_submit_chapter_tool() -> dict:
    """
    定义 submit_chapter 工具的 OpenAI function-calling 格式。
    LLM 看到这个定义，就知道怎么调用它、需要传什么参数。
    """
    return {
        "type": "function",
        "function": {
            "name": "submit_chapter",
            "description": "提交你撰写的章节内容。当你完成所有搜索和写作后，必须调用此工具提交。",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "章节的完整 Markdown 内容（2000-4000字）"
                    },
                    "citations": {
                        "type": "array",
                        "description": "引用列表",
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
                    }
                },
                "required": ["content", "citations"]
            }
        }
    }


# ============================================================
# 2. 解析 submit_chapter 的返回结果
#    把 LLM 提交的 JSON 转成 ChapterDraft 对象
# ============================================================

def parse_submit_result(arguments: str, chapter_id: str, chapter_title: str) -> ChapterDraft:
    """
    解析 LLM 调用 submit_chapter 时传入的参数，转为 ChapterDraft。

    参数:
        arguments: LLM 传的 JSON 字符串
        chapter_id: 当前章节 ID（来自 sub_task）
        chapter_title: 当前章节标题（来自 sub_task）

    返回:
        ChapterDraft 对象
    """
    data = json.loads(arguments)

    citations = []
    for i, cit in enumerate(data.get("citations", [])):
        citations.append(Citation(
            citation_id=f"{chapter_id}_cit_{i+1:03d}",
            source_title=cit.get("source_title", ""),
            source_url=cit.get("source_url"),
            source_doi=cit.get("source_doi"),
            authors=cit.get("authors"),
            year=cit.get("year"),
            snippet=cit.get("snippet", ""),
            chapter_id=chapter_id,
        ))

    content = data.get("content", "")
    return ChapterDraft(
        chapter_id=chapter_id,
        title=chapter_title,
        content=content,
        citations=citations,
        word_count=len(content),
    )


# ============================================================
# 3. Worker 节点函数（入口）
#    这是 LangGraph 调用的函数，接收 state，返回 state 更新
# ============================================================

async def worker_node(state: ResearchState) -> Dict[str, Any]:
    """
    Worker 节点入口。

    使用 Send 并行时，LangGraph 传入的不是完整的 ResearchState，
    而是 Send() 里指定的单个 sub_task 的数据。
    所以这里需要兼容两种情况：
    - 串行模式：从 state.sub_tasks[0] 取任务
    - 并行模式（Send）：直接从输入 dict 取 chapter_id, title 等
    """
    # 判断是 Send 并行输入还是完整 state
    # - 串行模式 : state 是完整的 ResearchState 对象,有 sub_tasks 属性
    # - Send 模式 : state 是 Send() 里传的 dict ,只有 chapter_id 、 title 等字段
    if hasattr(state, 'sub_tasks'):
        # 串行模式：从 sub_tasks 取第一个任务
        task = state.sub_tasks[0] if state.sub_tasks else None
        if not task:
            logger.error("Worker: 没有可执行的任务")
            return {"messages": [AIMessage(content="Worker: 无可用任务")]}
        chapter_id = task["chapter_id"]
        chapter_title = task["title"]
        description = task["description"]
        search_queries = task.get("search_queries", [])
    else:
        # Send 并行模式：直接从输入 dict 取数据
        chapter_id = state["chapter_id"]
        chapter_title = state["title"]
        description = state["description"]
        search_queries = state.get("search_queries", [])

    logger.info(f"Worker [{chapter_id}]: 开始调研 '{chapter_title}'")

    # 提取 language 和 compacted_summary（兼容 Send 和完整 state）
    if hasattr(state, 'language'):
        language = state.language
        compacted_summary = state.compacted_summary
    else:
        language = state.get("language", "zh")
        compacted_summary = state.get("compacted_summary")

    # 调用工具循环
    draft = await execute_worker_loop(
        chapter_id=chapter_id,
        chapter_title=chapter_title,
        description=description,
        search_queries=search_queries,
        language=language,
        compacted_summary=compacted_summary,
    )

    if draft is None:
        logger.error(f"Worker [{chapter_id}]: 工具循环未能生成章节")
        return {"messages": [AIMessage(content=f"章节 '{chapter_title}' 生成失败")]}

    logger.info(f"Worker [{chapter_id}]: 完成，字数={draft.word_count}，引用={len(draft.citations)}")

    return {
        "chapter_drafts": [draft],           # operator.add 会自动拼接
        "all_citations": draft.citations,     # operator.add 会自动拼接
        "messages": [AIMessage(content=f"章节 '{chapter_title}' 撰写完成")],
    }


# ============================================================
# 4. 章节自检（轻量规则引擎）
#    在提交前做快速检查，过滤明显的格式问题和无效引用
#    不调 LLM，纯规则检查，几乎不花时间
# ============================================================

def self_check_draft(draft: ChapterDraft) -> List[str]:
    """
    章节自检：在提交前做快速规则检查。

    检查项：
    1. 内容不为空
    2. 字数不低于最低要求
    3. 引用 URL 格式合法
    4. 引用必填字段完整

    参数:
        draft: 待检查的章节草稿

    返回:
        List[str]: 发现的问题列表，空列表表示无问题
    """
    issues = []

    # 1. 内容检查
    if not draft.content or not draft.content.strip():
        issues.append("章节内容为空")

    # 2. 字数检查（最低 200 字，低于此值可能是 LLM 没认真写）
    if draft.word_count < 200:
        issues.append(f"章节字数过少（{draft.word_count} 字），建议至少 200 字")

    # 3. 引用检查
    for cit in draft.citations:
        # 3a. 检查 URL 格式（如果有）
        if cit.source_url:
            if not cit.source_url.startswith(("http://", "https://")):
                issues.append(f"引用 '{cit.citation_id}' 的 URL 格式无效: {cit.source_url[:50]}")
        # 3b. 检查必填字段
        if not cit.source_title:
            issues.append(f"引用 '{cit.citation_id}' 缺少来源标题")
        if not cit.snippet:
            issues.append(f"引用 '{cit.citation_id}' 缺少原文片段")

    return issues


# ============================================================
# 5. 工具循环核心逻辑
#    LLM 反复调用工具，直到调用 submit_chapter 或超过 max_rounds
# ============================================================

async def execute_worker_loop(
    chapter_id: str,
    chapter_title: str,
    description: str,
    search_queries: List[str],
    language: str = "zh",
    compacted_summary: str | None = None,
    max_rounds: int = 8,
) -> ChapterDraft | None:
    """
    Worker 的工具循环。

    流程：
    1. 构建 system prompt（告诉 LLM 它的任务和可用工具）
    2. 从 registry 获取 search_web 等 MCP 工具
    3. 循环：LLM 调工具 → 执行工具 → 结果放回 messages → 继续
    4. LLM 调 submit_chapter → 解析返回 ChapterDraft
    """
    from app.tools.registry import get_registry

    # --- 第一步：获取可用工具 ---
    # submit_chapter 是本地工具（定义在本文件）
    available_tools = [create_submit_chapter_tool()]

    # 从 registry 获取 MCP 工具（search_web 等）
    try:
        registry = await get_registry()
        mcp_tools = registry.get_openai_tools()
        available_tools.extend(mcp_tools)
        if mcp_tools:
            logger.info(f"Worker [{chapter_id}]: 加载了 {len(mcp_tools)} 个 MCP 工具")
    except Exception as e:
        logger.warning(f"Worker [{chapter_id}]: MCP 工具加载失败，仅使用本地工具: {e}")

    # --- 第二步：构建 system prompt ---
    system_prompt = load_prompt(
        "worker_system",
        chapter_title=chapter_title,
        description=description,
        search_queries=search_queries,
        language=language,
        compacted_summary=compacted_summary,
    )

    # --- 第三步：初始化消息列表 ---
    messages = [{"role": "system", "content": system_prompt}]

    # --- 第四步：工具循环 ---
    llm = LLMTool()

    for round_num in range(max_rounds):
        logger.info(f"Worker [{chapter_id}]: 第 {round_num + 1}/{max_rounds} 轮")

        result = await llm.execute_with_tools(messages, available_tools)

        if not result.success:
            logger.error(f"Worker [{chapter_id}]: LLM 调用失败 — {result.error}")
            return None

        tool_calls = result.metadata.get("tool_calls")

        if not tool_calls:
            # LLM 没调工具 → 分阶段提醒
            # 前几轮 LLM 可能在思考或分析，引导它使用搜索工具
            # 后面轮次 LLM 可能忘了提交，催促它调用 submit_chapter
            messages.append({"role": "assistant", "content": result.content})

            if round_num < 2:
                # 前 2 轮：LLM 可能在思考，引导它使用搜索工具收集资料
                messages.append({
                    "role": "system",
                    "content": (
                        "你可以使用 search_web 等搜索工具来收集章节所需的资料。"
                        "收集到足够资料后，撰写章节内容并调用 submit_chapter 工具提交。"
                    )
                })
            else:
                # 3 轮以后：LLM 可能忘了提交，直接催促
                messages.append({
                    "role": "system",
                    "content": f"【提醒】你已经搜索了 {round_num + 1} 轮资料，足够撰写章节了。请立即基于已有资料撰写章节内容，并调用 submit_chapter 工具提交。不要继续搜索。"
                })
            continue

        # --- 处理每个工具调用 ---
        for tool_call in tool_calls:
            func_name = tool_call.function.name
            func_args = tool_call.function.arguments
            tool_call_id = tool_call.id

            # 把 LLM 的响应（带 tool_calls）加入消息历史
            messages.append({
                "role": "assistant",
                "content": result.content or "",
                "tool_calls": [{
                    "id": tool_call_id,
                    "type": "function",
                    "function": {"name": func_name, "arguments": func_args}
                }]
            })

            # === submit_chapter → 终结 ===
            if func_name == "submit_chapter":
                try:
                    draft = parse_submit_result(func_args, chapter_id, chapter_title)

                    # 章节自检：在返回前做快速规则检查
                    check_issues = self_check_draft(draft)
                    if check_issues:
                        # 有问题 → 把问题反馈给 LLM，让它修正后重新提交
                        issues_msg = "你的章节存在以下问题，请修正后重新提交：\n" + "\n".join(f"- {issue}" for issue in check_issues)
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call_id,
                            "content": issues_msg
                        })
                        logger.warning(f"Worker [{chapter_id}]: 自检发现 {len(check_issues)} 个问题，等待 LLM 修正")
                        continue

                    return draft
                except Exception as e:
                    error_msg = f"提交失败，JSON 格式错误: {e}。请修正后重新提交！"
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": error_msg
                    })
                    logger.warning(f"Worker [{chapter_id}]: submit 解析失败，等 LLM 修正: {e}")
                    continue # 继续循环,等 LLM 修正后重新提交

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
                    "content": f"工具调用失败: {e}，请基于你的知识自行判断"
                })

    # 超过 max_rounds，强制结束
    logger.warning(f"Worker [{chapter_id}]: 超过最大轮次 {max_rounds}，强制结束")
    return None
