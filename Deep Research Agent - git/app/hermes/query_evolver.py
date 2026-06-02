"""
Query Evolver — 搜索词智能进化引擎

职责：将原始搜索词转化为更精准、更专业、更高质量的搜索词列表，
      提升信息检索效率和准确性。

核心流程：
1. 策略库查询 → 2. 候选词生成（5种策略） → 3. 搜索验证 → 4. 质量评分 → 5. 策略库更新

五种进化策略：
1. 语言翻转：中英文互转，突破语言壁垒
2. 学术化：添加学术限定词，获取权威结果
3. 同义词替换：扩展关键词，提高召回率
4. 特异性增强：添加限定维度，提高精准度
5. 分解：拆分复合查询，聚焦单一主题

设计思路：
- 每种策略独立实现，便于新增/删除/调整
- 策略间无依赖，可并行执行
- LLM 驱动的策略（翻译、同义词、特异性）通过 LLMTool 调用
- 规则驱动的策略（学术化、分解）直接字符串操作
"""
import asyncio
import json
import re
from typing import List, Optional
from app.core.logger import logger
from app.tools.registry import get_registry
from app.hermes.strategy_store import find_strategy, save_strategy
from app.hermes.quality_scorer import score_search_results


# ============================================================
# 辅助函数
# ============================================================

def _detect_language(text: str) -> str:
    """
    检测文本语言。

    通过统计中文字符占比来判断：
    - 中文字符占比 > 30% → "zh"
    - 否则 → "en"

    参数:
        text: 待检测文本

    返回:
        "zh" 或 "en"
    """
    if not text:
        return "zh"
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    total_chars = len(text.strip())
    ratio = chinese_chars / total_chars if total_chars > 0 else 0
    return "zh" if ratio > 0.3 else "en"


def _deduplicate(candidates: List[str]) -> List[str]:
    """
    候选词去重。

    去除完全相同的候选词（不区分大小写），保留首次出现的顺序。

    参数:
        candidates: 原始候选词列表

    返回:
        去重后的候选词列表
    """
    seen = set()
    unique = []
    for c in candidates:
        normalized = c.strip().lower()
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique.append(c.strip())
    return unique


def _parse_search_results(content: str) -> List[dict]:
    """
    解析 search_web 返回的搜索结果。

    兼容多种返回格式：
    - JSON 数组：[{title, snippet, url}, ...]
    - JSON 对象：{results: [...], items: [...]}
    - 纯文本：尝试按行解析

    参数:
        content: search_web 返回的原始内容

    返回:
        解析后的结果列表，每个结果包含 title、snippet、url 字段
    """
    if not content:
        return []

    # 尝试 JSON 解析
    try:
        data = json.loads(content)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return data.get("results", data.get("items", []))
    except (json.JSONDecodeError, TypeError):
        pass

    return []


# ============================================================
# 五种进化策略
# 每种策略独立实现，接收 query + language，返回候选词列表
# ============================================================

async def _language_flip(query: str, language: str) -> List[str]:
    """
    策略1：语言翻转。

    功能：在一种语言搜索结果不理想时，自动转换为另一种语言进行搜索。
    实现：通过 LLM 翻译，保留专业术语的原始语言表达。

    适用场景：中文搜索结果不足时转英文搜索，反之亦然。
    示例："固态电池 缺点" → "solid state battery disadvantage"
    """
    llm = (await get_registry()).get_llm()
    target_lang = "en" if language == "zh" else "zh"
    lang_name = "英文" if target_lang == "en" else "中文"

    prompt = (
        f"请将以下搜索词翻译为{lang_name}。\n"
        f"要求：\n"
        f"1. 保留专业术语的原始语言表达（如技术名词、品牌名等不翻译）\n"
        f"2. 只返回翻译结果，不要任何解释\n"
        f"3. 如果已经是{lang_name}，直接返回原词\n\n"
        f"搜索词：{query}"
    )

    result = await llm.execute(prompt=prompt)
    if result.success and result.content.strip():
        translated = result.content.strip()
        if translated != query:
            return [translated]
    return []


async def _academic_enhance(query: str, language: str) -> List[str]:
    """
    策略2：学术化增强。

    功能：增强搜索词的学术严谨性，获取更权威的研究成果。
    实现：在搜索词后追加学术限定词。

    适用场景：需要获取学术研究、专业报告或权威数据时。
    示例："固态电池 量产时间" → "固态电池 量产时间 研究"
    """
    if language == "zh":
        academic_terms = ["研究", "综述", "学术论文"]
        candidates = [f"{query} {term}" for term in academic_terms]
    else:
        academic_terms = ["peer-reviewed", "research paper", "academic study"]
        candidates = [f"{query} {term}" for term in academic_terms]
    return candidates


async def _synonym_replace(query: str, language: str) -> List[str]:
    """
    策略3：同义词替换。

    功能：通过同义词扩展，扩大搜索范围，提高信息召回率。
    实现：用 LLM 分析关键词并生成同义词替换版本。

    适用场景：需要扩大搜索范围，避免因关键词单一导致的信息遗漏。
    示例："固态电池 缺点" → "固态电池 局限性 挑战"
    """
    llm = (await get_registry()).get_llm()

    prompt = (
        f"请为以下搜索词生成2个同义词替换版本。\n"
        f"要求：\n"
        f"1. 替换核心关键词为语义相近的同义词\n"
        f"2. 保持搜索意图不变\n"
        f"3. 每行一个，不要编号，不要解释\n\n"
        f"搜索词：{query}"
    )

    result = await llm.execute(prompt=prompt)
    if result.success and result.content.strip():
        candidates = [
            line.strip() for line in result.content.strip().split("\n")
            if line.strip() and line.strip() != query
        ]
        return candidates[:2]
    return []


async def _specificity_enhance(query: str, language: str) -> List[str]:
    """
    策略4：特异性增强。

    功能：为过于宽泛的搜索词添加限定条件，提高搜索精准度。
    实现：用 LLM 生成包含技术细节、时间范围、应用场景等限定维度的候选词。

    适用场景：原始搜索词过于宽泛，返回结果相关性低时。
    示例："固态电池" → "固态电池 硫化物电解质 界面阻抗 2025"
    """
    llm = (await get_registry()).get_llm()

    prompt = (
        f"请为以下搜索词生成2个更具体的版本。\n"
        f"要求：\n"
        f"1. 添加技术细节、时间范围、应用场景等限定维度\n"
        f"2. 保持核心主题不变\n"
        f"3. 每行一个，不要编号，不要解释\n\n"
        f"搜索词：{query}"
    )

    result = await llm.execute(prompt=prompt)
    if result.success and result.content.strip():
        candidates = [
            line.strip() for line in result.content.strip().split("\n")
            if line.strip() and line.strip() != query
        ]
        return candidates[:2]
    return []


async def _decompose(query: str, language: str) -> List[str]:
    """
    策略5：分解策略。

    功能：将过长或包含多个主题的复杂搜索词分解为多个独立的子查询。
    实现：用 LLM 分析复合搜索词中的多个主题，按逻辑关系拆分。

    适用场景：搜索词包含多个独立概念或问题，长度超过15个字符时。
    示例："固态电池商业化进程和核心玩家"
           → ["固态电池 商业化 时间线", "固态电池 核心企业 市场份额"]
    """
    if len(query) < 15:
        return []

    llm = (await get_registry()).get_llm()

    prompt = (
        f"请将以下复杂搜索词分解为2-3个独立的子搜索词。\n"
        f"要求：\n"
        f"1. 每个子搜索词聚焦单一主题\n"
        f"2. 保持搜索意图不变\n"
        f"3. 每行一个，不要编号，不要解释\n\n"
        f"搜索词：{query}"
    )

    result = await llm.execute(prompt=prompt)
    if result.success and result.content.strip():
        candidates = [
            line.strip() for line in result.content.strip().split("\n")
            if line.strip() and line.strip() != query
        ]
        return candidates[:3]
    return []


# ============================================================
# 核心函数
# ============================================================

async def evolve_query(query: str, language: str = "zh") -> List[str]:
    """
    进化搜索词，返回候选词列表。

    完整流程：
    1. 策略库查询 → 有匹配则直接返回历史最优结果
    2. 无匹配 → 用5种策略并行生成候选词
    3. 搜索验证 → 对候选词调用 search_web 获取搜索结果
    4. 质量评分 → 用 Quality Scorer 评估结果质量
    5. 策略库更新 → 将有效进化模式存入策略库供未来复用
    6. 返回排序后的候选词列表

    参数:
        query: 原始搜索词
        language: 搜索词语言，默认为"zh"（中文），可选"en"（英文）

    返回:
        list[str]: 进化后的候选搜索词列表，按推荐度排序，长度为5-10个

    设计说明：
    - 策略库命中时直接返回，避免重复计算
    - 5种策略独立执行，单个策略失败不影响其他策略
    - 搜索验证阶段并行调用 search_web，减少等待时间
    - 质量评分低于阈值时不保存到策略库，避免污染
    """
    # --- 第一步：策略库查询 ---
    # 检查是否有历史进化模式可以复用
    strategies = await find_strategy(
        pattern_type="search_query",
        query=query,
        min_gain=0.1,
        limit=3
    )

    if strategies:
        evolved = [s["evolved_fragment"] for s in strategies]
        logger.info(f"策略库命中: '{query}' → {evolved}")
        return evolved

    # --- 第二步：候选词生成 ---
    # 5种策略独立执行，互不干扰
    strategy_funcs = [
        ("language_flip", _language_flip),
        ("specificity_enhance", _specificity_enhance),
        ("academic_enhance", _academic_enhance),
        ("synonym_replace", _synonym_replace),
        ("decompose", _decompose),
    ]

    all_candidates = []

    # 并行执行所有策略（每个策略独立调 LLM，互不依赖）
    async def run_strategy(name, func):
        try:
            candidates = await func(query, language)
            if candidates:
                logger.debug(f"策略 '{name}' 生成: {candidates}")
            return candidates or []
        except Exception as e:
            logger.warning(f"策略 '{name}' 执行失败: {e}")
            return []

    tasks = [run_strategy(name, func) for name, func in strategy_funcs]
    results = await asyncio.gather(*tasks)
    for candidates in results:
        all_candidates.extend(candidates)

    # 去重
    all_candidates = _deduplicate(all_candidates)

    if not all_candidates:
        logger.info(f"所有策略均未生成候选词，返回原始查询: {query}")
        return [query]

    # --- 第三步 + 第四步：搜索验证 + 质量评分 ---
    # 对候选词调用 search_web 获取结果，然后用 Quality Scorer 评分
    try:
        registry = await get_registry()
        search_tool = registry.get("search_web")

        if search_tool:
            async def search_and_score(candidate: str) -> tuple:
                """对单个候选词执行搜索并评分"""
                try:
                    search_result = await search_tool.execute(
                        query=candidate,
                        max_results=5
                    )
                    if search_result.success and search_result.content:
                        results = _parse_search_results(search_result.content)
                        score = score_search_results(candidate, results)
                        return candidate, score
                except Exception as e:
                    logger.debug(f"候选词 '{candidate}' 搜索失败: {e}")
                return candidate, 0.0

            # 并行搜索所有候选词
            search_tasks = [search_and_score(c) for c in all_candidates]
            scored = await asyncio.gather(*search_tasks)

            # 按分数降序排列
            scored.sort(key=lambda x: x[1], reverse=True)
            ranked = [c for c, s in scored if s > 0]

            if ranked:
                all_candidates = ranked

            # --- 第五步：策略库更新 ---
            # 将质量提升明显的进化模式存入策略库
            best_candidate = all_candidates[0]
            best_score = scored[0][1] if scored else 0.0

            if best_score > 0.3:
                await save_strategy(
                    pattern_type="search_query",
                    original_fragment=query,
                    evolved_fragment=best_candidate,
                    quality_gain=best_score
                )
                logger.info(f"新策略已存入: '{query}' → '{best_candidate}' (gain={best_score:.2f})")
    except Exception as e:
        logger.warning(f"搜索验证阶段跳过: {e}")

    # --- 返回结果 ---
    # 确保原始查询在列表中作为保底
    if query not in all_candidates:
        all_candidates.insert(0, query)

    return all_candidates[:10]