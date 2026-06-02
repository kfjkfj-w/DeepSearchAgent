"""
Ref Verify MCP Server — 引用验证

基于 CrossRef API（免费，无需 API Key）。
提供 DOI 验证和论文标题搜索能力，用于 Reviewer 检查引用真实性。

API 文档：https://api.crossref.org/swagger-ui/index.html
"""
import json
import httpx
from mcp.server.fastmcp import FastMCP

server = FastMCP("ref-verify")

CROSSREF_API = "https://api.crossref.org"
HEADERS = {"User-Agent": "DeepResearchAgent/1.0 (mailto:research@example.com)"}


@server.tool()
async def verify_doi(doi: str) -> str:
    """
    验证 DOI 是否真实存在。

    当你需要以下操作时调用此工具：
    - 检查某个引用的 DOI 是否真实存在
    - 获取 DOI 对应的论文详细信息（标题、作者、年份）
    - 验证 Worker 生成的引用是否为幻觉

    Args:
        doi: 论文的 DOI（如 "10.1038/s41586-023-06033-2"）
    """
    if not doi or not doi.strip():
        return "DOI 为空，无法验证。"

    # 清理 DOI（去掉可能的前缀）
    doi = doi.strip()
    if doi.startswith("https://doi.org/"):
        doi = doi[len("https://doi.org/"):]
    if doi.startswith("http://dx.doi.org/"):
        doi = doi[len("http://dx.doi.org/"):]

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(
                f"{CROSSREF_API}/works/{doi}",
                headers=HEADERS,
            )

            if resp.status_code == 404:
                return json.dumps({
                    "status": "NOT_FOUND",
                    "doi": doi,
                    "message": f"DOI '{doi}' 不存在。该引用可能是虚假的。",
                }, ensure_ascii=False)

            resp.raise_for_status()
            data = resp.json()

        work = data.get("message", {})

        title = work.get("title", ["未知标题"])[0] if work.get("title") else "未知标题"
        authors = []
        for author in work.get("author", [])[:5]:
            name = f"{author.get('given', '')} {author.get('family', '')}".strip()
            if name:
                authors.append(name)
        year = work.get("published-print", work.get("published-online", {}))
        year_str = str(year.get("date-parts", [[None]])[0][0]) if year else "未知"
        journal = work.get("container-title", [""])[0] if work.get("container-title") else ""
        citations = work.get("is-referenced-by-count", 0)

        result = {
            "status": "VERIFIED",
            "doi": doi,
            "title": title,
            "authors": ", ".join(authors),
            "year": year_str,
            "journal": journal,
            "citation_count": citations,
            "message": "DOI 验证通过，引用真实存在。",
        }

        return json.dumps(result, ensure_ascii=False)

    except httpx.HTTPStatusError as e:
        return json.dumps({
            "status": "ERROR",
            "doi": doi,
            "message": f"CrossRef API 错误: HTTP {e.response.status_code}",
        }, ensure_ascii=False)
    except Exception as e:
        return json.dumps({
            "status": "ERROR",
            "doi": doi,
            "message": f"验证失败: {str(e)}",
        }, ensure_ascii=False)


@server.tool()
async def search_by_title(title: str, max_results: int = 3) -> str:
    """
    通过论文标题搜索 DOI 和详细信息。

    当你需要以下操作时调用此工具：
    - 某个引用没有 DOI，需要查找其 DOI
    - 验证某篇论文是否存在（通过标题模糊匹配）
    - 获取论文的完整引用信息

    Args:
        title: 论文标题（支持模糊搜索）
        max_results: 最大返回结果数，默认 3
    """
    if not title or not title.strip():
        return "标题为空，无法搜索。"

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(
                f"{CROSSREF_API}/works",
                params={
                    "query.title": title,
                    "rows": max_results,
                    "select": "DOI,title,author,published-print,published-online,container-title,is-referenced-by-count",
                },
                headers=HEADERS,
            )
            resp.raise_for_status()
            data = resp.json()

        items = data.get("message", {}).get("items", [])
        if not items:
            return json.dumps({
                "status": "NOT_FOUND",
                "query": title,
                "message": f"未找到与 '{title}' 匹配的论文。",
            }, ensure_ascii=False)

        results = []
        for work in items:
            doi = work.get("DOI", "")
            paper_title = work.get("title", ["未知标题"])[0] if work.get("title") else "未知标题"
            authors = []
            for author in work.get("author", [])[:3]:
                name = f"{author.get('given', '')} {author.get('family', '')}".strip()
                if name:
                    authors.append(name)
            year = work.get("published-print", work.get("published-online", {}))
            year_str = str(year.get("date-parts", [[None]])[0][0]) if year else "未知"
            journal = work.get("container-title", [""])[0] if work.get("container-title") else ""

            results.append({
                "doi": doi,
                "title": paper_title,
                "authors": ", ".join(authors),
                "year": year_str,
                "journal": journal,
            })

        return json.dumps({
            "status": "FOUND",
            "query": title,
            "results": results,
        }, ensure_ascii=False)

    except Exception as e:
        return json.dumps({
            "status": "ERROR",
            "query": title,
            "message": f"搜索失败: {str(e)}",
        }, ensure_ascii=False)


if __name__ == "__main__":
    server.run(transport="stdio")
