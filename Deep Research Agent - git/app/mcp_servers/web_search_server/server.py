"""
Web Search MCP Server — 统一的网络搜索接口
支持 Tavily / DashScope 等多提供商，基于配置切换
"""
import os
import json
import httpx
from mcp.server.fastmcp import FastMCP

server = FastMCP("web-search")

# 从环境变量读取配置
PROVIDER = os.environ.get("MCP_WEBSEARCH_PROVIDER", "tavily")
API_KEY = os.environ.get("MCP_WEBSEARCH_API_KEY", "")
BASE_URL = os.environ.get("MCP_WEBSEARCH_BASE_URL", "")
MAX_RESULTS = int(os.environ.get("MCP_WEBSEARCH_MAX_RESULTS", "5"))


async def _search_tavily(query: str, max_results: int) -> str:
    """Tavily Search API"""
    url = BASE_URL or "https://api.tavily.com/search"
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(url, json={
            "api_key": API_KEY,
            "query": query,
            "max_results": max_results,
            "include_answer": True,
        })
        resp.raise_for_status()
        data = resp.json()

    results = []
    if data.get("answer"):
        results.append(f"**AI 摘要**: {data['answer']}\n")

    for item in data.get("results", []):
        title = item.get("title", "")
        snippet = item.get("content", "")
        link = item.get("url", "")
        results.append(f"**{title}**\n{snippet}\n链接: {link}")

    return "\n\n---\n\n".join(results) if results else "未找到相关结果"


async def _search_dashscope(query: str, max_results: int) -> str:
    """DashScope WebSearch API（阿里云）"""
    url = BASE_URL or "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            url,
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": "qwen-plus",
                "input": {"messages": [{"role": "user", "content": f"搜索并总结：{query}"}]},
                "parameters": {
                    "enable_search": True,
                    "search_options": {"max_search_results": max_results},
                },
            },
        )
        resp.raise_for_status()
        data = resp.json()

    content = data.get("output", {}).get("choices", [{}])[0].get("message", {}).get("content", "")
    return content if content else "未找到相关结果"


@server.tool()
async def search_web(query: str, max_results: int = 5) -> str:
    """
    通过互联网搜索最新信息。

    当你需要以下信息时调用此工具：
    - 验证某个方法是否是最新 SOTA
    - 查找某篇论文的最新引用或讨论
    - 了解某个技术领域的最新进展
    - 验证某个声明是否有公开证据支持

    Args:
        query: 搜索查询
        max_results: 最大返回结果数，默认 5
    """
    if not API_KEY:
        return "Web 搜索未配置 API Key。请基于你的知识自行判断。"

    try:
        if PROVIDER == "tavily":
            return await _search_tavily(query, max_results)
        elif PROVIDER == "dashscope":
            return await _search_dashscope(query, max_results)
        else:
            return f"不支持的搜索提供商: {PROVIDER}。请基于你的知识自行判断。"
    except Exception as e:
        return f"Web 搜索失败: {e}。请基于你的知识自行判断。"


if __name__ == "__main__":
    server.run(transport="stdio")
