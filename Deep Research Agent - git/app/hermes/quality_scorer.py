import jieba
import re


def _tokenize(text: str) -> list[str]:
    """
    对文本进行分词，支持中英文混合。

    策略：
    - 使用正则将文本拆分为"中文段"和"非中文段"
    - 中文段用 jieba 分词
    - 英文/数字段按空格拆分
    - 过滤掉单字符和无意义的标点符号

    参数:
        text: 待分词的文本

    返回:
        分词后的 token 列表
    """
    if not text or not text.strip():
        return []

    tokens = []

    # 按中文字符和非中文字符分段处理
    # \u4e00-\u9fff 是 Unicode 中的中日韩统一表意文字范围
    segments = re.split(r'([\u4e00-\u9fff]+)', text)

    for seg in segments:
        if not seg.strip():
            continue
        if re.match(r'^[\u4e00-\u9fff]+$', seg):
            # 中文段：用 jieba 分词，过滤单字
            words = [w for w in jieba.lcut(seg) if len(w.strip()) > 1]
            tokens.extend(words)
        else:
            # 非中文段（英文、数字等）：按空格拆分，过滤短词
            words = [w.strip().lower() for w in seg.split() if len(w.strip()) > 1]
            tokens.extend(words)

    return tokens


def score_search_results(query: str, results: list) -> float:
    """
    给搜索结果打分。

    打分逻辑：
    1. 对搜索关键词进行分词，得到关键词集合（去重）
    2. 对每个 result，检查其 title + snippet 中包含多少个关键词
    3. 命中率 = 命中关键词数 / 总关键词数 × 100%
    4. 最终分数 = 所有 result 命中率的算术平均值

    参数：
        query: 原始搜索词
        results: Tavily 返回的结果列表，每个是 dict，包含 title, url, snippet

    返回：
        0.0-100.0 的平均命中率分数（保留两位小数）

    错误处理：
        - 空 results 列表 → 返回 0.0
        - 空 query → 返回 0.0
        - result 缺少 title 或 snippet → 视为空字符串
    """
    # --- 边界情况处理 ---
    if not results or not query:
        return 0.0

    # --- 第一步：对查询关键词分词并去重 ---
    keywords = set(_tokenize(query))
    if not keywords:
        return 0.0

    total_keywords = len(keywords)

    # --- 第二步：遍历每个 result，计算命中率 ---
    hit_rates = []

    for result in results:
        # 安全获取 title 和 snippet，缺失时视为空字符串
        title = result.get("title", "") or ""
        snippet = result.get("snippet", "") or ""

        # 合并 title 和 snippet 作为待匹配文本
        combined_text = f"{title} {snippet}".lower()

        # 统计命中了多少个关键词
        matched_count = sum(1 for kw in keywords if kw.lower() in combined_text)

        # 计算命中率
        hit_rate = (matched_count / total_keywords) * 100
        hit_rates.append(hit_rate)

    # --- 第三步：计算平均命中率，归一化到 0.0-1.0 ---
    if not hit_rates:
        return 0.0

    avg_score = sum(hit_rates) / len(hit_rates)

    # 归一化到 0.0-1.0（avg_score 原始范围是 0-100）
    return round(avg_score / 100, 2)