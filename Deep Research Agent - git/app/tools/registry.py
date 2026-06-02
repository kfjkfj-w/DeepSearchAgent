"""
Tool Registry — 工具注册表 + 工厂
管理所有可用工具，提供统一的获取和生命周期管理

设计目标：
1. 集中管理所有工具（LLM Tool + MCP Tool）
2. 提供统一的工具发现机制（转换为 OpenAI function-calling 格式）
3. 管理 MCP Tool 的连接生命周期（批量连接/清理）
4. 支持懒初始化，按需创建工具实例

使用场景：
- Agent 启动时通过 get_registry() 获取所有可用工具
- 调用 get_openai_tools() 获取工具定义，传递给 LLM
- LLM 决定调用某个工具时，通过 get(name) 获取工具实例并执行
"""
import os
from typing import Dict, List, Any, Optional
from mcp import StdioServerParameters
from .base import Tool, ToolResult
from .llm_tool import LLMTool
from .mcp_tool import MCPTool
from app.core.config import settings
from app.core.logger import logger
from app.core.path_utils import PROJECT_ROOT


class ToolRegistry:
    """工具注册表 — 管理 LLM Tool 和 MCP Tool 的生命周期
    
    职责：
    1. 存储所有已注册的工具（通过 name -> tool 映射）
    2. 提供工具查询接口（get、get_llm）
    3. 批量管理 MCP 工具的连接/断开
    4. 导出 OpenAI function-calling 格式的工具定义
    
    使用示例：
        # 方式1：手动管理
        registry = ToolRegistry()
        registry.register(some_tool)
        await registry.connect_all_mcp()
        tool = registry.get("tool_name")
        result = await tool.execute(...)
        await registry.cleanup()
        
        # 方式2：使用异步上下文管理器（推荐）
        async with ToolRegistry() as registry:
            tool = registry.get("tool_name")
            result = await tool.execute(...)
    """

    def __init__(self):
        # 工具注册表：键为工具名称（字符串），值为工具实例
        # 包含所有类型的工具（LLMTool、MCPTool 等）
        self._tools: Dict[str, Any] = {}  # name -> Tool
        
        # LLM 工具实例（单例，始终可用）
        # 用于向 LLM 发起对话/推理请求
        self._llm: LLMTool = LLMTool()
        
        # MCP 工具列表（专门维护，用于批量连接/清理）
        # 只包含 MCPTool 类型的工具
        self._mcp_tools: List[MCPTool] = []

    def get_llm(self) -> LLMTool:
        """获取 LLM 工具实例
        
        返回:
            LLMTool: 大语言模型工具，用于发起对话请求
        
        使用场景：
            registry.get_llm().execute(prompt="请分析这篇论文")
        """
        return self._llm

    def register(self, tool: Any):
        """注册一个工具到注册表
        
        参数:
            tool: 工具实例，必须有 name 属性
        
        工作流程：
        1. 将工具添加到通用注册表（_tools），通过工具名索引
        2. 如果是 MCPTool 类型，额外添加到 MCP 工具列表（_mcp_tools）
           这样可以在 connect_all_mcp() 和 cleanup() 中批量管理
        
        注意：
        - 如果工具名已存在，会被覆盖
        - LLMTool 不需要调用此方法注册（已在 __init__ 中创建）
        """
        # 添加到通用注册表
        self._tools[tool.name] = tool
        
        # 如果是 MCP 工具，额外维护到专用列表
        if isinstance(tool, MCPTool):
            self._mcp_tools.append(tool)

    def get(self, name: str) -> Any:
        """根据名称获取工具
        
        参数:
            name: 工具名称（如 "search_knowledge_base"）
        
        返回:
            工具实例，如果不存在则返回 None
        
        使用场景：
            tool = registry.get("verify_doi")
            if tool:
                result = await tool.execute(doi="10.1234/xxx")
        """
        return self._tools.get(name)

    def get_openai_tools(self) -> List[Dict[str, Any]]:
        """收集所有工具的 OpenAI function-calling 定义
        
        这个方法的作用是将所有注册的工具转换为 OpenAI API 能理解的格式，
        然后传递给 LLM，让 LLM 知道有哪些工具可用以及如何调用它们。
        
        返回:
            List[Dict]: 工具定义列表，格式如下：
            [
                {
                    "type": "function",
                    "function": {
                        "name": "search_knowledge_base",
                        "description": "...",
                        "parameters": {...}
                    }
                },
                ...
            ]
        
        使用场景：
            # 在调用 LLM 时传递工具定义
            tools_def = registry.get_openai_tools()
            response = await llm.execute_with_tools(
                messages=messages,
                tools=tools_def
            )
        """
        tools = []
        for tool in self._tools.values():
            # 调用每个工具的 to_openai_tool() 方法获取定义
            spec = tool.to_openai_tool()
            # 过滤掉空定义（如 LLMTool 返回 {}）
            if spec:
                tools.append(spec)
        return tools

    async def connect_all_mcp(self):
        """初始化所有 MCP Tool 的连接
        
        批量启动所有 MCP Server 子进程并建立 session。
        这个方法通常在应用启动时调用一次。
        
        注意：
        - 每个工具的 connect() 是幂等的（已连接则跳过）
        - 单个工具连接失败不会中断其他工具的连接
        - 失败的工具会被记录日志，但不会从注册表中移除
        """
        for tool in self._mcp_tools:
            try:
                await tool.connect()
            except Exception as e:
                # 单个工具连接失败不影响其他工具
                logger.error(f"MCP Tool '{tool.name}' 连接失败: {e}")

    async def cleanup(self):
        """关闭所有 MCP Tool 连接
        
        在应用退出或需要释放资源时调用。
        会关闭所有 MCP Server 子进程，清理相关资源。
        """
        for tool in self._mcp_tools:
            await tool.cleanup()
        # 清空列表，防止重复清理
        self._mcp_tools.clear()

    async def __aenter__(self):
        """异步上下文管理器入口：支持 async with 语法
        
        使用方式：
            async with ToolRegistry() as registry:
                # 进入时自动调用 connect_all_mcp()
                tool = registry.get("search_knowledge_base")
                result = await tool.execute(query="...")
            # 退出时自动调用 cleanup()
        """
        await self.connect_all_mcp()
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


async def create_default_registry() -> ToolRegistry:
    """创建默认注册表（仅 LLM Tool，向后兼容）
    
    返回一个空的注册表，只包含 LLMTool，不包含任何 MCP 工具。
    用于简单场景或测试环境，不需要外部 MCP Server。
    
    返回:
        ToolRegistry: 只包含 LLM 工具的注册表
    """
    return ToolRegistry()


async def create_mcp_registry() -> ToolRegistry:
    """创建带 MCP 工具的注册表 — 注册 web_search + scholar + ref_verify"""
    registry = ToolRegistry()

    # 共享的环境变量（设置 PYTHONPATH 让子进程能找到项目模块）
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    # ==================== Web Search MCP ====================
    websearch_key = os.environ.get("MCP_WEBSEARCH_API_KEY", "")
    if websearch_key:
        try:
            web_search_params = StdioServerParameters(
                command="python",
                args=["-m", "app.mcp_servers.web_search_server.server"],
                cwd=str(PROJECT_ROOT),
                env=env,
            )

            web_search_tool = MCPTool(
                tool_name="search_web",
                tool_description="通过互联网搜索最新信息。用于查找技术进展、验证数据、获取最新引用。",
                tool_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "搜索查询"},
                        "max_results": {"type": "integer", "description": "最大返回结果数", "default": 5},
                    },
                    "required": ["query"],
                },
                server_params=web_search_params,
            )

            registry.register(web_search_tool)
            logger.info("Web Search MCP 注册成功")
        except Exception as e:
            logger.warning(f"Web Search MCP 注册失败: {e}")
    else:
        logger.info("Web Search MCP 未配置 API Key，跳过注册")

    # ==================== Scholar Search MCP ====================
    # Semantic Scholar API（免费，无需 API Key）
    try:
        scholar_params = StdioServerParameters(
            command="python",
            args=["-m", "app.mcp_servers.scholar_server.server"],
            cwd=str(PROJECT_ROOT),
            env=env,
        )

        scholar_tool = MCPTool(
            tool_name="search_scholar",
            tool_description="搜索学术论文（Semantic Scholar）。用于查找论文详情、验证引用、获取学术数据。",
            tool_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索查询"},
                    "max_results": {"type": "integer", "description": "最大返回结果数", "default": 5},
                },
                "required": ["query"],
            },
            server_params=scholar_params,
        )

        registry.register(scholar_tool)
        logger.info("Scholar Search MCP 注册成功")
    except Exception as e:
        logger.warning(f"Scholar Search MCP 注册失败: {e}")

    # ==================== Ref Verify MCP ====================
    # CrossRef API（免费，无需 API Key）
    try:
        ref_verify_params = StdioServerParameters(
            command="python",
            args=["-m", "app.mcp_servers.ref_verify_server.server"],
            cwd=str(PROJECT_ROOT),
            env=env,
        )

        verify_doi_tool = MCPTool(
            tool_name="verify_doi",
            tool_description="验证 DOI 是否真实存在。用于检查引用是否为幻觉。",
            tool_schema={
                "type": "object",
                "properties": {
                    "doi": {"type": "string", "description": "论文的 DOI"},
                },
                "required": ["doi"],
            },
            server_params=ref_verify_params,
        )

        search_by_title_tool = MCPTool(
            tool_name="search_by_title",
            tool_description="通过论文标题搜索 DOI。用于查找缺失的引用信息。",
            tool_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "论文标题"},
                    "max_results": {"type": "integer", "description": "最大返回结果数", "default": 3},
                },
                "required": ["title"],
            },
            server_params=ref_verify_params,
        )

        registry.register(verify_doi_tool)
        registry.register(search_by_title_tool)
        logger.info("Ref Verify MCP 注册成功（verify_doi + search_by_title）")
    except Exception as e:
        logger.warning(f"Ref Verify MCP 注册失败: {e}")

    return registry


# ==================== 模块级单例 ====================
# 全局注册表实例（初始为 None）
# 使用模块级变量实现单例模式，确保整个应用只有一个注册表实例
_registry: Optional[ToolRegistry] = None


async def get_registry() -> ToolRegistry:
    """获取全局工具注册表（懒初始化）
    
    这是外部代码获取注册表的标准方式。
    第一次调用时会创建完整的 MCP 注册表，后续调用返回同一实例。
    
    返回:
        ToolRegistry: 全局唯一的工具注册表实例
    
    使用场景：
        # 在 Agent 或其他模块中获取注册表
        registry = await get_registry()
        llm = registry.get_llm()
        tool = registry.get("search_knowledge_base")
    
    注意：
    - 这是懒初始化（Lazy Initialization），只有在第一次调用时才创建
    - 创建后缓存在模块级变量 _registry 中
    - 后续调用直接返回缓存实例，不会重复创建
    """
    global _registry
    if _registry is None:
        # 第一次调用：创建完整的 MCP 注册表
        _registry = await create_mcp_registry()
    return _registry
