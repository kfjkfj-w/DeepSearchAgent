"""
上下文压缩器 — 借鉴 Claude Code 的 AUTOCOMPACT 机制
当 Token 接近阈值时，自动触发历史思考过程的摘要压缩
"""
import json
from typing import List, Dict, Any, Tuple


class ContextCompactor:
    """上下文压缩器：用 LLM 将长对话历史压缩为简要摘要"""

    def __init__(self, keep_recent: int = 3):
        """
        Args:
            keep_recent: 保留最近 N 条消息不压缩
        """
        self.keep_recent = keep_recent

    async def compact(
        self,
        messages: List[Dict[str, Any]],
        llm: Any,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """
        执行压缩： 减少大模型调用的时候使用的token的量
        1. 保留 system prompt（第一条）
        2. 中间消息用 LLM 生成摘要
        3. 保留最近 N 条消息原文

        Returns:
            (compacted_messages, summary_text)
        """
        if len(messages) <= self.keep_recent + 1:
            return messages, ""

        # 分割：system + middle + recent
        system_msg = messages[0]
        middle = messages[1:-self.keep_recent]
        recent = messages[-self.keep_recent:]

        # 构造摘要 prompt
        middle_text = self._serialize_messages(middle)
        summary_prompt = (
            "请将以下学术论文评审对话历史压缩为简要摘要。"
            "保留：已发现的关键问题、工具调用结果、重要决策。"
            "丢弃：重复信息、工具调用的中间过程、格式性消息。\n\n"
            f"对话历史：\n{middle_text}"
        )

        result = await llm.execute(prompt=summary_prompt)
        summary = result.content if result.success else "（摘要生成失败，历史上下文已丢失）"

        # 组装压缩后的消息列表
        compacted = [
            system_msg,
            {"role": "system", "content": f"【历史评审摘要】\n{summary}"},
            *recent,# 保留最近 N 条消息原文 列表解包
            ]

        return compacted, summary

    def _serialize_messages(self, messages: List[Dict[str, Any]]) -> str:
        """将消息列表序列化为可读文本"""
        parts = []
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if isinstance(content, str) and content:
                # 截断过长内容
                if len(content) > 500:
                    content = content[:500] + "..."
                parts.append(f"[{role}]: {content}")
        return "\n".join(parts) if parts else "（无历史消息）"
