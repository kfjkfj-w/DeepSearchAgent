"""
Scholar MCP Server — 学术论文搜索

基于 Semantic Scholar API（免费，无需 API Key）。
提供学术论文搜索和详情查询能力。

API 文档：https://api.semanticscholar.org/api-docs/
"""
import json
import httpx
from mcp.server.fastmcp import FastMCP

server = FastMCP("scholar-search")

SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1"
DEFAULT_FIELDS = "title,authors,year,abstract,citationCount,url,externalIds"


@server.tool()
async def search_scholar(query: str, max_results: int = 5) -> str:
    """
    搜索学术论文（Semantic Scholar）。

    当你需要以下信息时调用此工具：
    - 查找某篇论文的详细信息（作者、年份、摘要）
    - 搜索某个研究领域的最新学术论文
    - 获取论文的引用次数和影响力
    - 验证某个引用是否真实存在

    Args:
        query: 搜索查询（如 "solid state battery 2025"）
        max_results: 最大返回结果数，默认 5
    """
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(
                f"{SEMANTIC_SCHOLAR_API}/paper/search",
                params={
                    "query": query,
                    "limit": max_results,
                    "fields": DEFAULT_FIELDS,
                },
            )
            resp.raise_for_status()
            data = resp.json()

        papers = data.get("data", [])
        if not papers:
            return "未找到相关学术论文。请基于你的知识自行判断。"

        results = []
        for paper in papers:
            title = paper.get("title", "未知标题")
            authors = ", ".join(a.get("name", "") for a in paper.get("authors", [])[:3])
            if len(paper.get("authors", [])) > 3:
                authors += " et al."
            year = paper.get("year", "未知年份")
            abstract = paper.get("abstract", "无摘要")
            citations = paper.get("citationCount", 0)
            url = paper.get("url", "")

            # 提取 DOI
            doi = paper.get("externalIds", {}).get("DOI", "")

            result = f"**{title}**\n"
            result += f"作者: {authors}\n"
            result += f"年份: {year} | 引用次数: {citations}\n"
            if doi:
                result += f"DOI: {doi}\n"
            if url:
                result += f"链接: {url}\n"
            result += f"摘要: {abstract[:300]}..."

            results.append(result)

        return "\n\n---\n\n".join(results)

    except httpx.HTTPStatusError as e:
        return f"Semantic Scholar API 错误: {e.response.status_code}。请基于你的知识自行判断。"
    except Exception as e:
        return f"学术搜索失败: {e}。请基于你的知识自行判断。"


@server.tool()
async def get_paper_details(paper_id: str) -> str:
    """
    获取论文的详细信息。

    支持的 paper_id 格式：
    - Semantic Scholar ID: "649def34f8be52c8b66281af98ae884c09aef38b"
    - DOI: "DOI:10.1234/xxx"
    - ArXiv: "ARXIV:2301.12345"
    - PubMed: "PMID:12345678"

    Args:
        paper_id: 论文标识符
    """
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(
                f"{SEMANTIC_SCHOLAR_API}/paper/{paper_id}",
                params={"fields": DEFAULT_FIELDS + ",references,citations"},
            )
            resp.raise_for_status()
            paper = resp.json()

        title = paper.get("title", "未知标题")
        authors = ", ".join(a.get("name", "") for a in paper.get("authors", []))
        year = paper.get("year", "未知年份")
        abstract = paper.get("abstract", "无摘要")
        citations = paper.get("citationCount", 0)
        url = paper.get("url", "")
        doi = paper.get("externalIds", {}).get("DOI", "")

        result = f"**{title}**\n"
        result += f"作者: {authors}\n"
        result += f"年份: {year} | 引用次数: {citations}\n"
        if doi:
            result += f"DOI: {doi}\n"
        if url:
            result += f"链接: {url}\n"
        result += f"\n**摘要**:\n{abstract}"

        # 引用的论文（前 5 篇）
        refs = paper.get("references", [])
        if refs:
            result += f"\n\n**参考文献** (前 5 篇，共 {len(refs)} 篇):"
            for ref in refs[:5]:
                ref_title = ref.get("title", "未知")
                result += f"\n- {ref_title}"

        return result

    except httpx.HTTPStatusError as e:
        return f"论文查询失败: HTTP {e.response.status_code}"
    except Exception as e:
        return f"论文查询失败: {e}"


if __name__ == "__main__":
    server.run(transport="stdio")
