"""
Tool 抽象层
定义 Tool Protocol 和 ToolResult，让节点和工具实现解耦
"""
from pydantic import BaseModel, Field
from typing import Protocol, runtime_checkable, Dict, Any


class ToolResult(BaseModel):# 工具返回值：success + content + metadata + error
    """工具执行结果"""
    success: bool
    content: str = Field(description="工具输出文本（已截断）")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="工具特定元数据")
    error: str | None = None


@runtime_checkable  # 让 Protocol 支持 isinstance() 运行时类型检查,无需显式继承即可验证接口实现
class Tool(Protocol):# 工具协议：name + description + execute() + to_openai_tool()
    """工具协议 — 所有工具（LLM / MCP）必须实现此接口"""

    @property  # 将方法转为只读属性,调用时用 tool.name 而非 tool.name()
    def name(self) -> str:
        """工具名称"""
        ...

    @property  # 同上,让 description 可以像属性一样访问
    def description(self) -> str:
        """工具描述 — 会注入到 LLM 的 system prompt 中"""
        ...

    async def execute(self, **kwargs) -> ToolResult:
        """执行工具"""
        ...

    def to_openai_tool(self) -> dict:
        """转换为 OpenAI function-calling 格式"""
        ...
