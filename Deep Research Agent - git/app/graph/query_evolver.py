"""
Query Evolver 节点 — 搜索词智能进化

职责：在 Planner 生成 sub_tasks 之后、Worker 开始搜索之前，
      用 Hermes 引擎对每个搜索词进行进化优化。

数据流：
1. 读取 Planner 输出的 sub_tasks
2. 收集所有唯一的搜索词
3. 对每个搜索词调用 Hermes evolve_query()
4. 将进化后的搜索词更新回 sub_tasks
5. 记录进化日志到 search_strategy_log

存储机制：
- evolve_query() 内部自动将高质量进化模式保存到 MongoDB strategies 集合
- 下次遇到相同或相似的搜索词时，直接从策略库返回历史最优结果
"""
from typing import Dict, Any, List
from langchain_core.messages import AIMessage
from app.graph.state import ResearchState
from app.hermes.query_evolver import evolve_query
from app.core.logger import logger


async def query_evolver_node(state: ResearchState) -> Dict[str, Any]:
    """
    Hermes 搜索词进化节点入口。

    遍历 sub_tasks 中所有搜索词，去重后逐个进化，
    将进化后的搜索词列表更新回 sub_tasks。
    """
    sub_tasks = state.sub_tasks
    if not sub_tasks:
        logger.info("QueryEvolver: 无 sub_tasks，跳过")
        return {}

    logger.info(f"QueryEvolver: 开始进化 {len(sub_tasks)} 个章节的搜索词")

    # 收集所有唯一的搜索词（去重，避免重复调用 LLM）
    unique_queries = set()
    for task in sub_tasks:
        for q in task.get("search_queries", []):
            if q and q.strip():
                unique_queries.add(q.strip())

    if not unique_queries:
        logger.info("QueryEvolver: 无搜索词需要进化")
        return {}

    logger.info(f"QueryEvolver: 共 {len(unique_queries)} 个唯一搜索词需要进化")

    # 逐个进化搜索词
    evolved_map: Dict[str, List[str]] = {}
    evolution_log: List[Dict[str, Any]] = []

    for query in sorted(unique_queries):
        try:
            evolved = await evolve_query(query, state.language)
            evolved_map[query] = evolved

            # 记录进化日志
            log_entry = {
                "original": query,
                "evolved": evolved,
                "language": state.language,
            }
            evolution_log.append(log_entry)

            if evolved and evolved[0] != query:
                logger.info(f"QueryEvolver: '{query}' → '{evolved[0]}' (共 {len(evolved)} 个候选)")
            else:
                logger.debug(f"QueryEvolver: '{query}' 无需进化")
        except Exception as e:
            logger.warning(f"QueryEvolver: 搜索词 '{query}' 进化失败: {e}")
            evolved_map[query] = [query]

    # 更新 sub_tasks 中的搜索词
    updated_count = 0
    for task in sub_tasks:
        original_queries = task.get("search_queries", [])
        evolved_queries: List[str] = []
        for q in original_queries:
            q = q.strip()
            if q in evolved_map:
                # 用进化后的词替换原始词
                evolved_queries.extend(evolved_map[q])
            else:
                evolved_queries.append(q)

        # 去重并限制数量（最多保留 8 个）
        seen = set()
        deduped = []
        for q in evolved_queries:
            q_lower = q.lower().strip()
            if q_lower not in seen:
                seen.add(q_lower)
                deduped.append(q)
        task["search_queries"] = deduped[:8]

        if deduped != original_queries:
            updated_count += 1

    logger.info(f"QueryEvolver: 完成，{updated_count}/{len(sub_tasks)} 个章节的搜索词已进化")

    return {
        "sub_tasks": sub_tasks,
        "search_strategy_log": evolution_log,
        "messages": [AIMessage(content=f"Hermes 搜索词进化完成，共进化 {len(unique_queries)} 个搜索词")],
    }