"""
MCP Tool — 包装 MCP Client，长连接池模式
启动一次子进程，后续复用 session

MCP (Model Context Protocol) 是一种标准协议，用于让 LLM 与外部工具/服务交互。
本模块通过 stdio（标准输入输出）与 MCP Server 子进程通信，采用长连接模式
避免每次调用都重新启动进程，提升性能。
"""
import json
from typing import Any
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from .base import Tool, ToolResult
from app.core.logger import logger


class MCPTool:
    """MCP 工具客户端 — 长连接池模式
    
    工作原理：
    1. 启动一个 MCP Server 子进程（通过 stdio 通信）
    2. 建立 ClientSession 长连接
    3. 后续工具调用复用该 session，无需重复启动进程
    
    使用示例：
        # 方式1：手动管理连接
        tool = MCPTool(...)
        await tool.connect()
        result = await tool.execute(param1="value")
        await tool.cleanup()
        
        # 方式2：使用异步上下文管理器（推荐）
        async with MCPTool(...) as tool:
            result = await tool.execute(param1="value")
    """

    def __init__(
        self,
        tool_name: str,                    # 工具名称，如 "file_search"
        tool_description: str,             # 工具描述，用于告诉 LLM 这个工具的作用
        tool_schema: dict,                 # 工具参数的 JSON Schema 定义
        server_params: StdioServerParameters,  # MCP Server 的启动参数（命令、参数等）
    ):
        # 保存工具元信息
        self._tool_name = tool_name
        self._tool_description = tool_description
        self._tool_schema = tool_schema
        self._server_params = server_params
        
        # 连接相关状态（初始为空）
        self._session: ClientSession | None = None        # MCP 客户端会话
        self._exit_stack: AsyncExitStack | None = None    # 异步资源管理器，用于自动清理

    @property
    def name(self) -> str:
        """工具名称属性（符合 Tool 基类接口约定）"""
        return self._tool_name

    @property
    def description(self) -> str:
        """工具描述属性（符合 Tool 基类接口约定）"""
        return self._tool_description

    async def connect(self):
        """启动 MCP Server 子进程并初始化 session（整个生命周期只调用一次）
        
        连接流程：
        1. 创建 AsyncExitStack（用于管理多个异步上下文）
        2. 启动子进程，获取读写流（stdio_client）
        3. 基于读写流创建 ClientSession
        4. 初始化 session（握手、能力协商等）
        
        如果已经连接过，则直接返回（幂等操作）
        """
        # 幂等检查：如果已经连接，直接返回
        if self._session is not None:
            return

        # 创建异步退出栈，用于管理资源生命周期
        self._exit_stack = AsyncExitStack()
        try:
            # 启动 MCP Server 子进程，获取标准输入输出流
            # stdio_client 会启动子进程并返回 (read_stream, write_stream)
            read_stream, write_stream = await self._exit_stack.enter_async_context(
                stdio_client(self._server_params)
            )
            
            # 基于读写流创建 MCP 客户端会话
            # ClientSession 负责协议层的消息编解码
            self._session = await self._exit_stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            
            # 初始化 session（发送初始化请求、协商协议版本等）
            await self._session.initialize()
            
            logger.info(f"MCP Tool '{self._tool_name}' 已连接")
        except Exception as e:
            # 连接失败时记录日志并清理资源，然后重新抛出异常
            logger.error(f"MCP Tool '{self._tool_name}' 连接失败: {e}")
            await self.cleanup()
            raise

    async def execute(self, **kwargs) -> ToolResult:
        """调用 MCP Server 上的工具
        
        参数:
            **kwargs: 工具调用参数，会传递给 MCP Server 上的对应工具函数
        
        返回:
            ToolResult: 包含成功/失败状态、结果内容、元数据
        
        工作流程：
        1. 检查是否已连接，未连接则自动连接
        2. 通过 session.call_tool() 调用远程工具
        3. 解析响应内容（可能是多段文本）
        4. 封装为 ToolResult 返回
        """
        # 懒连接：如果 session 未建立，先尝试连接
        if self._session is None:
            try:
                await self.connect()
            except Exception as e:
                # 连接失败直接返回错误结果
                return ToolResult(
                    success=False,
                    content=f"MCP 服务连接失败: {e}",
                    error=str(e)
                )

        try:
            # 通过 MCP 协议调用远程工具
            # self._tool_name 是工具名称，kwargs 是工具参数
            result = await self._session.call_tool(self._tool_name, arguments=kwargs)

            # 拼接响应内容（MCP 响应可能包含多个内容块）
            content = ""
            if result.content:
                for item in result.content:
                    # 如果内容块有 text 属性（文本类型），提取文本
                    if hasattr(item, "text"):
                        content += item.text
                    else:
                        # 其他类型（如图片、资源等）转为字符串
                        content += str(item)

            # 返回成功结果
            return ToolResult(
                success=True,
                content=content,
                metadata={"tool_name": self._tool_name}  # 记录实际调用的工具名
            )
        except Exception as e:
            # 工具调用失败
            logger.error(f"MCP Tool '{self._tool_name}' 调用失败: {e}")
            return ToolResult(
                success=False,
                content=f"工具调用失败: {e}，请基于你的知识自行判断",  # 提示 LLM 自行处理
                error=str(e)
            )

    async def cleanup(self):
        """关闭 MCP Server 子进程，释放所有相关资源
        
        清理流程：
        1. 关闭 AsyncExitStack（会自动关闭所有通过它管理的资源）
        2. 清空 session 和 exit_stack 引用
        3. 记录日志
        
        注意：清理后如果需要再次使用，需要重新调用 connect()
        """
        if self._exit_stack is not None:
            try:
                # 关闭退出栈，会触发所有已注册资源的清理
                # 包括关闭子进程、关闭读写流等
                await self._exit_stack.aclose()
            except Exception as e:
                # 清理过程中的异常只记录警告，不抛出
                logger.warning(f"MCP Tool '{self._tool_name}' 清理异常: {e}")
            finally:
                # 无论是否异常，都清空引用
                self._exit_stack = None
                self._session = None
                logger.info(f"MCP Tool '{self._tool_name}' 已断开")

    def to_openai_tool(self) -> dict:
        """将 MCP 工具转换为 OpenAI function-calling 格式
        
        返回的字典可以直接传递给 OpenAI API 的 tools 参数，
        让 LLM 知道这个工具的存在以及如何调用它。
        
        返回格式示例：
        {
            "type": "function",
            "function": {
                "name": "file_search",
                "description": "在文件中搜索内容",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "path": {"type": "string"}
                    },
                    "required": ["query"]
                }
            }
        }
        """
        return {
            "type": "function",
            "function": {
                "name": self._tool_name,
                "description": self._tool_description,
                "parameters": self._tool_schema  # 直接使用传入的 JSON Schema
            }
        }

    async def __aenter__(self):
        """异步上下文管理器入口：支持 async with 语法
        
        使用方式：
            async with MCPTool(...) as tool:
                result = await tool.execute(...)
            # 退出时自动调用 cleanup()
        """
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口：自动清理资源
        
        参数:
            exc_type: 异常类型（如果没有异常则为 None）
            exc_val: 异常实例
            exc_tb: 异常回溯对象
        
        返回:
            False: 表示不抑制异常（如果有异常会继续传播）
        """
        await self.cleanup()
        return False
