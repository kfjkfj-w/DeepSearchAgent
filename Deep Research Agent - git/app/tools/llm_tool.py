"""
LLM Tool — 包装 AsyncOpenAI
支持纯文本模式和工具调用模式
"""
from typing import List, Dict, Any, Optional
from openai import AsyncOpenAI
from .base import Tool, ToolResult
from app.core.config import settings
from app.core.logger import logger


class LLMTool:
    """LLM 工具 — 封装 OpenAI 兼容 API 调用"""

    def __init__(self):
        self._client: Optional[AsyncOpenAI] = None

    @property
    def name(self) -> str:
        return "llm"

    @property
    def description(self) -> str:
        return "大语言模型推理"

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=settings.llm.api_key,
                base_url=settings.llm.base_url
            )
        return self._client

    async def execute(self, prompt: str = "", messages: List[Dict] | None = None, **kwargs) -> ToolResult:
        """纯文本模式：单次 LLM 调用"""
        client = self._get_client()

        if messages is None:
            messages = [{"role": "user", "content": prompt}]

        try:
            response = await client.chat.completions.create(
                model=settings.llm.default_model,
                messages=messages,
                temperature=settings.llm.temperature,
                **kwargs
            )
            content = response.choices[0].message.content or ""
            return ToolResult(
                success=True,
                content=content,
                metadata={
                    "finish_reason": response.choices[0].finish_reason,
                    "usage": {
                        "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                        "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                    }
                }
            )
        except Exception as e:
            logger.error(f"LLM 调用失败: {e}")
            return ToolResult(success=False, content="", error=str(e))

    async def execute_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]]
    ) -> ToolResult:
        """工具模式：LLM 可以选择调用工具或直接回答"""
        client = self._get_client()

        try:
            response = await client.chat.completions.create(
                model=settings.llm.default_model,
                messages=messages,
                tools=tools if tools else None,
                tool_choice="auto" if tools else None,
                temperature=settings.llm.temperature,
            )

            choice = response.choices[0]
            message = choice.message

            return ToolResult(
                success=True,
                content=message.content or "",
                metadata={
                    "tool_calls": message.tool_calls,
                    "finish_reason": choice.finish_reason,
                    "usage": {
                        "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                        "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                    }
                }
            )
        except Exception as e:
            logger.error(f"LLM 工具模式调用失败: {e}")
            return ToolResult(success=False, content="", error=str(e))

    def to_openai_tool(self) -> dict:
        return {}
