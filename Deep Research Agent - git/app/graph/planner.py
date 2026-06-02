"""
Planner 节点 — 研报大纲生成器
职责：接收用户的 topic，输出 outline（大纲）+ sub_tasks（任务工单）
模式：单次 LLM 调用，无工具循环（最简单的节点）
"""
import json
from typing import Dict, Any
from langchain_core.messages import AIMessage
from app.tools.llm_tool import LLMTool
from app.core.load_prompt import load_prompt
from app.graph.state import ResearchState
from app.core.logger import logger


async def planner_node(state: ResearchState) -> Dict[str, Any]:
    topic = state.topic
    if topic is None:
        raise ValueError("Topic is None")
    prompt = load_prompt(
        "planner_system",
        topic = topic,
        language = state.language,
        depth = state.depth
    )
    llm = LLMTool()
    logger.info(f"调用大模型生成大纲：{llm.name}")

    # 简单的单次调用llm 不需要很复杂的带有工具的调用
    response = await llm.execute(
        prompt=prompt
    )
    if not response.success:
        logger.error(f"Planner: LLM 调用失败 — {response.error}")
        return {"consecutive_errors": state.consecutive_errors + 1}
    try:
        raw = response.content.strip()
        # LLM 有时会用 json ...  包裹 JSON，需要先提取
        # 举个例子：
        # ```json
        # {"outline": "研究主题", "sub_tasks": [{"chapter": "研究背景", "task": "研究背景"}]}
       
        # ```
        if raw.startswith("```"):
            raw = raw.split("\n",1)[1] # 去掉第一行 ```json
            raw = raw.rsplit("```", 1)[0]  # 去掉最后的 ```
            raw = raw.strip()

        data = json.loads(raw)
        outline = data["outline"]
        sub_tasks = data["sub_tasks"]
        logger.info(f"Planner: 生成 {len(sub_tasks)} 个章节任务")
        # 4. 返回 state 更新 — LangGraph 会自动合并这些字段到 ResearchState
        return {
            "outline": outline,
            "sub_tasks": sub_tasks,
            "messages": [AIMessage(content=f"大纲已生成，共 {len(sub_tasks)} 个章节")],
            "consecutive_errors": 0,
            }
    except (json.JSONDecodeError, KeyError) as e:
        # JSON 解析失败或缺少必要字段
        logger.error(f"Planner: JSON 解析失败 — {e}")
        logger.debug(f"Planner: LLM 原始输出 — {response.content[:500]}")
        return {"consecutive_errors": state.consecutive_errors + 1}
