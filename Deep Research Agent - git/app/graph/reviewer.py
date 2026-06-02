"""
Reviewer 节点 — 研报质量审查与幻觉检测

职责：对 Assembler 生成的 final_report 进行事实核查，发现并标记幻觉/错误。
输出：review_notes（总体评价）+ hallucination_flags（问题标记列表）

核心模式：Agentic Tool Loop（工具循环）
- LLM 自主决定是否需要搜索验证、搜索什么、何时提交审查报告
- 我们只控制最大轮次（max_rounds）和可用工具列表

与 Worker 的区别：
- Worker 是"写"：搜索资料 → 撰写章节
- Reviewer 是"审"：阅读报告 → 核查事实 → 标记问题
"""
import json
from typing import Dict, Any, List
from langchain_core.messages import AIMessage
from app.tools.llm_tool import LLMTool
from app.core.load_prompt import load_prompt
from app.graph.state import ResearchState
from app.core.logger import logger


def create_submit_review_tool() -> dict:
    """
    定义 submit_review 工具的 OpenAI function-calling 格式。

    LLM 看到这个 JSON 定义后，会知道：
    1. 有一个工具叫 submit_review
    2. 什么时候调用：完成所有审查后
    3. 需要传什么参数：review_notes + hallucination_flags
    4. 每个参数的结构和约束

    返回的 dict 结构遵循 OpenAI function-calling 规范：
    - type: "function" 表示这是一个可调用的函数
    - function.name: 工具名称，LLM 通过这个名字来调用
    - function.parameters: 参数 schema，LLM 据此生成合法的 JSON 参数

    设计要点：
    - review_notes 是字符串，用于存放总体评价
    - hallucination_flags 是数组，每条记录一个问题
    - 每个问题包含 chapter_id、issue_type、severity、description、suggested_fix
    - issue_type 使用 enum 枚举，限制 LLM 只能从预定义类型中选择
    - severity 分 HIGH/LOW 两级，便于后续分级处理
    - hallucination_flags 允许空数组（[]），表示没有发现问题
    """
    return {
        "type": "function",
        "function": {
            "name": "submit_review",
            "description": (
                "提交完整的审查报告。当你完成对所有章节的事实核查与幻觉检测后，"
                "必须调用此工具提交总体评价和所有发现的问题。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "review_notes": {
                        "type": "string",
                        "description": "对整份文档的总体评价，包括数据准确性、引用可靠性等方面的总结意见。"
                    },
                    "hallucination_flags": {
                        "type": "array",
                        "description": "发现的所有幻觉或错误标记列表。如果没有发现问题，请传入空数组。",
                        "items": {
                            "type": "object",
                            "properties": {
                                "chapter_id": {
                                    "type": "string",
                                    "description": "出现问题的章节 ID。"
                                },
                                "issue_type": {
                                    "type": "string",
                                    "enum": [
                                        "factual_contradiction",  # 事实矛盾：同一份报告中前后说法不一致
                                        "fake_citation",          # 虚假引用：引用的来源不存在或内容不匹配
                                        "duplicate_citation",     # 重复引用：同一来源被多次引用但标注为不同文献
                                        "unsupported_claim",      # 无依据的主张：声称的事实没有引用支撑
                                        "other"                   # 其他：不属于以上分类的问题
                                    ],
                                    "description": "问题的类型。"
                                },
                                "severity": {
                                    "type": "string",
                                    "enum": ["HIGH", "LOW"],
                                    "description": "问题的严重程度。HIGH 表示必须修正，LOW 表示建议修正。"
                                },
                                "description": {
                                    "type": "string",
                                    "description": "对问题的详细描述，说明为何认为此处存在幻觉或错误。"
                                },
                                "suggested_fix": {
                                    "type": "string",
                                    "description": "建议的修复方式，例如应替换为哪一个正确的引用或事实。"
                                }
                            },
                            "required": [
                                "chapter_id",
                                "issue_type",
                                "severity",
                                "description",
                                "suggested_fix"
                            ]
                        }
                    }
                },
                "required": ["review_notes", "hallucination_flags"]
            }
        }
    }


# 最大工具循环轮次：LLM 最多调用 max_rounds 次 LLM（含搜索验证和提交）
# 超过此轮次仍未提交审查报告，则强制结束并返回超时信息
# 设置为 10 是因为审查通常比撰写需要更多轮验证（需要逐条核实引用）
max_rounds = 10


def parse_submit_result(research_id: str, response: str) -> Dict[str, Any]:
    """
    解析 submit_review 工具的调用结果，提取 review_notes 和 hallucination_flags。

    参数:
        research_id: 研究任务 ID，用于日志追踪
        response: LLM 返回的 JSON 字符串（submit_review 的 arguments 参数）

    返回:
        Dict[str, Any]: 包含 review_notes 和 hallucination_flags 的字典
        如果解析失败，返回 None

    设计说明：
    - 使用 data.get() 而非 data[] 访问字段，防止 LLM 漏传某个字段时直接崩溃
    - 解析失败时返回 None，由调用方（reviewer_node）决定如何处理
    - 返回的 dict 结构直接匹配 ResearchState 中的 review_notes 和 hallucination_flags 字段
    """
    try:
        data = json.loads(response)
    except json.JSONDecodeError:
        logger.error(f"Research [{research_id}]: 无法解析 submit_review 工具调用结果 — {response}")
        return None
    return {
        "review_notes": data.get("review_notes", ""),
        "hallucination_flags": data.get("hallucination_flags", [])
    }


async def reviewer_node(state: ResearchState) -> Dict[str, Any]:
    """
    审查节点入口 — LangGraph 工作流中的 Reviewer 节点。

    职责：
    1. 读取 Assembler 生成的 final_report
    2. 对报告进行事实核查和幻觉检测
    3. 输出 review_notes（总体评价）和 hallucination_flags（问题标记列表）

    参数:
        state: ResearchState 对象，包含 final_report 等字段

    返回:
        Dict[str, Any]: 包含 review_notes 和 hallucination_flags 的字典
        LangGraph 会自动将这些字段合并到 ResearchState 中

    工作流程：
    1. 获取可用工具（submit_review + MCP 搜索工具）
    2. 构建 system prompt（告诉 LLM 它的审查任务）
    3. 进入工具循环：LLM 自主决定搜索验证 → 提交审查报告
    4. 返回审查结果

    设计说明：
    - 与 Worker 节点共享相同的 Agentic Tool Loop 模式
    - Reviewer 可以调用 search_web 等 MCP 工具来验证报告中的事实和引用
    - 如果 MCP 工具加载失败，Reviewer 仅基于自身知识进行审查（降级运行）
    """
    from app.tools.registry import get_registry

    # --- 第一步：获取可用工具 ---
    # submit_review 是本地工具（定义在本文件），用于提交审查结果
    available_tools = [create_submit_review_tool()]

    # 从 registry 获取 MCP 工具（search_web 等），用于验证事实和引用
    try:
        registry = await get_registry()
        mcp_tools = registry.get_openai_tools()
        available_tools.extend(mcp_tools)
        if mcp_tools:
            logger.info(f"Research [{state.research_id}]: 加载了 {len(mcp_tools)} 个 MCP 工具")
    except Exception as e:
        # 容错降级：MCP 工具加载失败时，Reviewer 仅基于自身知识审查
        logger.warning(f"Research [{state.research_id}]: MCP 工具加载失败，仅使用本地工具: {e} ")

    # --- 第二步：构建 system prompt ---
    # 从 state 中获取 final_report，注入到 prompt 中让 LLM 审查
    final_report = state.final_report

    system_prompt = load_prompt(
        "reviewer_system",
        final_report=final_report,
    )

    # --- 第三步：初始化消息列表 ---
    # system prompt 固定在第一条，后续追加 LLM 的响应和工具调用结果
    messages = [{"role": "system", "content": system_prompt}]

    llm = LLMTool()

    # --- 第四步：工具循环（Agentic Tool Loop）---
    # LLM 自主决定：
    #   - 是否需要搜索验证（调 search_web 核实事实）
    #   - 搜索什么内容（生成搜索词）
    #   - 何时提交审查报告（调 submit_review）
    for round_num in range(max_rounds):
        logger.info(f"Research [{state.research_id}]: 第 {round_num + 1}/{max_rounds} 轮")

        # 调用 LLM，传入消息历史和可用工具列表
        result = await llm.execute_with_tools(messages, available_tools)

        if not result.success:
            # LLM 调用失败（如 API 超时、网络错误），返回默认错误信息
            logger.error(f"Research [{state.research_id}]: LLM 调用失败 — {result.error}")
            return {"review_notes": "审查失败：LLM 调用出错", "hallucination_flags": []}

        # 检查 LLM 是否调用了工具
        tool_calls = result.metadata.get("tool_calls")

        if not tool_calls:
            messages.append({"role": "assistant", "content": result.content})

            if round_num <4 :
                # 前 4 轮：LLM 可能在思考，温和引导它调用工具
                messages.append({
                    "role": "system",
                    "content": (
                        "你可以使用 search_web 工具来核实报告中的事实和引用。"
                        "审查完成后，请调用 submit_review 工具提交审查报告。"
                    )
                })
            else:
                # 4 轮以后：LLM 可能忘了提交，直接提醒
                messages.append({
                    "role": "system",
                    "content": f"【提醒】你已经审查了 {round_num + 1} 轮，已有足够信息。请立即调用 submit_review 工具提交审查报告。"
                })
            continue

        # --- 处理每个工具调用 ---
        # LLM 可能一次返回多个工具调用（虽然通常只有一个）
        for tool_call in tool_calls:
            func_name = tool_call.function.name
            func_args = tool_call.function.arguments
            tool_call_id = tool_call.id

            # 把 LLM 的响应（带 tool_calls）加入消息历史
            # 这是 ReAct 模式的关键：LLM 的"思考"必须保留在上下文中
            messages.append({
                "role": "assistant",
                "content": result.content or "",
                "tool_calls": [{
                    "id": tool_call_id,
                    "type": "function",
                    "function": {"name": func_name, "arguments": func_args}
                }]
            })

            # === 分支 1: submit_review → 审查完成，提交结果 ===
            if func_name == "submit_review":
                try:
                    submit_result = parse_submit_result(state.research_id, func_args)
                    # 正常返回审查结果，LangGraph 会自动合并到 ResearchState
                    return submit_result
                except Exception as e:
                    # JSON 格式错误 → 告诉 LLM 错误信息，让它修正后重新提交
                    error_msg = f"提交失败，JSON 格式错误: {e}。请修正后重新提交！"
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": error_msg
                    })
                    logger.warning(f"Reviewer [{state.research_id}]: submit 解析失败，等 LLM 修正: {e}")
                    continue

            # === 分支 2: MCP 工具（search_web 等）===
            # Reviewer 可以通过搜索来验证报告中的事实和引用
            tool = registry.get(func_name)
            if tool is None:
                # LLM 调用了不存在的工具 → 告知错误
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": f"工具 '{func_name}' 不存在。"
                })
                continue

            try:
                # 执行 MCP 工具（如搜索），并将结果放回消息历史
                tool_result = await tool.execute(**json.loads(func_args))
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": tool_result.content
                })
            except Exception as e:
                # 工具执行失败 → 告知 LLM 基于自身知识判断
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": f"工具调用失败: {e}，请基于你的知识自行判断"
                })

    # --- 第五步：超时保护 ---
    # 超过 max_rounds 仍未提交 → 强制结束，返回超时信息
    # 这是防止 LLM 陷入无限循环的最后防线
    logger.warning(f"Research [{state.research_id}]: 超过最大轮次 {max_rounds}，强制结束")
    return {"review_notes": "审查超时：超过最大轮次", "hallucination_flags": []}