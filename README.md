# DeepSearchAgent

# Deep Research Agent

> 基于多智能体协作的深度调研与长研报生成系统

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.135+-green.svg)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.1.2-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 项目简介

Deep Research Agent 是一个基于 **LangGraph 状态机** 和 **多智能体架构** 的自动化深度调研系统。用户只需输入一个研究主题（如"调研固态电池商业化"），系统即可自动完成：

1. **智能规划** — 将复杂主题拆解为多个子任务
2. **并行搜索** — 多 Worker 并行执行网络搜索与信息收集
3. **搜索词进化** — Hermes 引擎自动优化搜索词，提升检索质量
4. **交叉验证** — Reviewer 审查报告，检测幻觉与逻辑矛盾
5. **自动修复** — Refiner 修复问题，Reviewer 再次验证
6. **研报生成** — 按学术规范生成结构化的 Markdown 长研报

---

## 核心特性

### 多智能体架构

| Agent | 职责 | 说明 |
|-------|------|------|
| **Planner** | 任务规划 | 将用户主题拆解为大纲 + N 个子任务 |
| **Worker** | 信息收集 | 并行执行搜索、阅读、信息提取 |
| **Assembler** | 报告组装 | 将各章节草稿拼接为完整研报 |
| **Reviewer** | 质量审查 | 交叉验证，检测幻觉与矛盾 |
| **Refiner** | 问题修复 | 根据 Reviewer 反馈修复章节 |
| **Hermes** | 搜索词进化 | 5 种策略优化搜索词，跨会话学习 |

### 技术亮点

- **LangGraph 状态机** — 支持并行执行、条件路由、自纠错循环
- **共享黑板模式** — 通过 `ResearchState` 实现 Agent 间通信
- **Map-Reduce 模式** — Planner 分发任务，多 Worker 并行，结果自动合并
- **反馈循环** — Reviewer → Refiner → Reviewer 自纠错机制
- **MCP 协议** — 标准化的工具调用接口，支持搜索、学术查询等
- **Hermes 自进化** — 基于 MongoDB 的策略库，跨会话复用最优搜索模式

---

## 系统架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FastAPI 应用层                                │
│  POST /research/start  →  启动研究任务                               │
│  GET  /research/stream/{id}  →  SSE 实时事件流                       │
│  GET  /research/report/{id}  →  获取最终研报                         │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     LangGraph 状态机 (Graph)                         │
│                                                                     │
│  用户输入 ──► Planner ──► QueryEvolver ──┐                          │
│                          (Hermes)         │                          │
│                                         ▼                          │
│                          ┌── Worker_1 ──┐                           │
│                          ├── Worker_2 ──┤  ← 并行执行                │
│                          ├── Worker_3 ──┤                           │
│                          └── Worker_N ──┘                           │
│                                         │                           │
│                                         ▼                           │
│                          Assembler ──► Reviewer                     │
│                                         │                           │
│                                    有问题？                          │
│                                   ┌──┴──┐                          │
│                                  是     否                          │
│                                   │      │                           │
│                                   ▼      ▼                           │
│                              Refiner   END                           │
│                                 │                                    │
│                                 └────► Reviewer (再次检查)            │
│                                                                     │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        基础设施层                                     │
│                                                                     │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐            │
│  │ MongoDB  │  │ MCP      │  │ Tool     │  │ Memory   │            │
│  │ 策略库   │  │ Servers  │  │ Registry │  │ 偏好/事实 │            │
│  │ 会话事实 │  │ 搜索/学术 │  │ LLM/MCP  │  │ 用户偏好 │            │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘            │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 项目结构

```
Deep Research Agent/
├── app/
│   ├── api/                    # FastAPI 应用层
│   │   ├── app.py              # FastAPI 实例 + 生命周期管理
│   │   ├── routes.py           # HTTP 路由（启动/SSE/获取报告）
│   │   ├── schemas.py          # 请求/响应数据模型
│   │   └── event_bus.py        # SSE 事件总线
│   │
│   ├── core/                   # 核心基础设施
│   │   ├── config.py           # 全局配置管理（LLM/MongoDB/MCP/安全/日志）
│   │   ├── logger.py           # 日志系统
│   │   ├── load_prompt.py      # Prompt 模板加载器
│   │   ├── path_utils.py       # 路径工具
│   │   └── context_compact.py  # 上下文压缩
│   │
│   ├── graph/                  # LangGraph 状态机
│   │   ├── state.py            # ResearchState 定义（共享黑板）
│   │   ├── graph_builder.py    # 工作流构建器（节点 + 边）
│   │   ├── planner.py          # Planner 节点（任务规划）
│   │   ├── worker.py           # Worker 节点（信息收集）
│   │   ├── assembler.py        # Assembler 节点（报告组装）
│   │   ├── reviewer.py         # Reviewer 节点（质量审查）
│   │   ├── refiner.py          # Refiner 节点（问题修复）
│   │   └── query_evolver.py    # QueryEvolver 节点（Hermes 接入点）
│   │
│   ├── hermes/                 # Hermes 搜索词进化引擎
│   │   ├── query_evolver.py    # 5 种进化策略 + 主流程编排
│   │   ├── strategy_store.py   # MongoDB 策略库（记忆模块）
│   │   └── quality_scorer.py   # 搜索结果质量评分
│   │
│   ├── mcp_servers/            # MCP 工具服务器
│   │   ├── web_search_server/  # 网络搜索服务
│   │   ├── scholar_server/     # 学术搜索服务（DBLP/arXiv）
│   │   └── ref_verify_server/  # 引用验证服务
│   │
│   ├── memory/                 # 记忆系统
│   │   ├── user_preferences.py # 用户偏好存储
│   │   └── session_facts.py    # 会话事实存储（跨 Worker 共享）
│   │
│   ├── storage/                # 存储层
│   │   └── mongodb_client.py   # MongoDB 客户端
│   │
│   ├── tools/                  # 工具系统
│   │   ├── registry.py         # 工具注册表
│   │   ├── base.py             # 工具基类
│   │   ├── llm_tool.py         # LLM 工具
│   │   └── mcp_tool.py         # MCP 工具
│   │
│   └── utils/                  # 工具函数
│       └── pdf_converter.py    # PDF 转换
│
├── knowledge_base/             # 知识库
│   └── general/                # 通用知识（引用格式、研究方法等）
│
├── prompts/                    # Prompt 模板
│   ├── planner_system.prompt   # Planner 系统提示词
│   ├── worker_system.prompt    # Worker 系统提示词
│   ├── assembler_system.prompt # Assembler 系统提示词
│   ├── reviewer_system.prompt  # Reviewer 系统提示词
│   ├── refiner_system.prompt   # Refiner 系统提示词
│   └── query_evolution.prompt  # 查询进化提示词
│
├── logs/                       # 日志目录
├── main.py                     # 入口文件
├── pyproject.toml              # 项目依赖
└── .env                        # 环境变量配置
```

---

## 快速开始

### 环境要求

- Python 3.11+
- MongoDB（本地或远程）
- LLM API 密钥（支持 SiliconFlow / OpenAI 兼容接口）

### 安装步骤

#### 1. 克隆项目

```bash
git clone https://github.com/your-username/deep-research-agent.git
cd deep-research-agent
```

#### 2. 安装依赖

```bash
pip install -e .
# 或使用 uv
uv sync
```

#### 3. 配置环境变量

复制 `.env.example` 为 `.env` 并填写配置：

```bash
cp .env.example .env
```

核心配置项：

```env
# === LLM 配置 ===
SILICONFLOW_API_KEY=your_api_key_here
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
SILICONFLOW_MODEL=Qwen/Qwen2.5-72B-Instruct

# === MongoDB ===
MONGO_URL=mongodb://localhost:27017
MONGO_DB_NAME=deep_research_agent

# === MCP 搜索服务 ===
MCP_WEBSEARCH_PROVIDER=tavily
MCP_WEBSEARCH_API_KEY=your_tavily_api_key
MCP_WEBSEARCH_MAX_RESULTS=5

# === 日志 ===
LOG_CONSOLE_ENABLE=True
LOG_CONSOLE_LEVEL=INFO
LOG_FILE_ENABLE=True
LOG_FILE_LEVEL=DEBUG
```

#### 4. 启动 MongoDB

```bash
# macOS (Homebrew)
brew services start mongodb-community

# Linux (systemd)
sudo systemctl start mongod

# Windows
net start MongoDB
```

#### 5. 启动服务

```bash
uvicorn app.api.app:app --reload --host 0.0.0.0 --port 8000
```

服务启动后访问：
- API 文档：http://localhost:8000/docs
- 健康检查：http://localhost:8000/health

---

## API 使用

### 1. 启动研究任务

```bash
curl -X POST http://localhost:8000/research/start \
  -H "Content-Type: application/json" \
  -d '{
    "topic": "调研固态电池商业化进展",
    "language": "zh",
    "depth": "comprehensive"
  }'
```

响应：

```json
{
  "research_id": "res_a1b2c3d4",
  "status": "started"
}
```

### 2. 订阅实时事件流

```bash
curl http://localhost:8000/research/stream/res_a1b2c3d4
```

SSE 事件类型：

| 事件 | 说明 |
|------|------|
| `planner_done` | 任务规划完成 |
| `worker_done` | Worker 完成章节 |
| `assembler_done` | 报告组装完成 |
| `reviewer_done` | 审查完成 |
| `done` | 全部完成 |
| `error` | 发生错误 |

### 3. 获取最终研报

```bash
curl http://localhost:8000/research/report/res_a1b2c3d4
```

---

## 核心模块详解

### LangGraph 工作流

```
Planner → QueryEvolver → [Worker×N] → Assembler → Reviewer → [Refiner] → END
```

**数据流**：

1. **Planner** 接收用户主题，生成大纲和 N 个子任务
2. **QueryEvolver** 用 Hermes 引擎优化所有搜索词（去重后逐个进化）
3. **route_to_workers** 为每个子任务创建一个 `Send("worker", task_data)`
4. **N 个 Worker** 并行执行，各自返回章节草稿
5. **operator.add** reducer 自动合并所有章节到 `chapter_drafts` 列表
6. **Assembler** 按顺序拼接为完整研报
7. **Reviewer** 交叉验证，输出审查意见和幻觉标记
8. **should_refine** 判断：有 HIGH 问题 → Refiner → Reviewer（再次检查），无 → END

### Hermes 搜索词进化

**5 种进化策略**：

| 策略 | 说明 | 示例 |
|------|------|------|
| 语言翻转 | 中英文互转，突破语言壁垒 | "固态电池 缺点" → "solid state battery disadvantage" |
| 学术化 | 添加学术限定词 | "固态电池 量产时间" → "固态电池 量产时间 研究" |
| 同义词替换 | 扩展关键词 | "固态电池 缺点" → "固态电池 局限性 挑战" |
| 特异性增强 | 添加限定维度 | "固态电池" → "固态电池 硫化物电解质 界面阻抗 2025" |
| 分解 | 拆分复合查询 | "固态电池商业化进程和核心玩家" → 2-3 个子查询 |

**自进化流程**：

```
策略库查询 → 候选词生成（5种策略并行） → 搜索验证 → 质量评分 → 策略库更新
```

**数据存储**：进化结果自动保存到 MongoDB `strategies` 集合，下次遇到类似搜索词时直接复用历史最优结果。

### 工具系统

**ToolRegistry** 统一管理所有工具：

```python
# 获取注册表
registry = await get_registry()

# 获取 LLM 工具
llm = registry.get_llm()
result = await llm.execute(prompt="分析这篇论文")

# 获取 MCP 工具
search = registry.get("search_web")
results = await search.execute(query="固态电池")
```

### 记忆系统

| 模块 | 存储位置 | 作用 |
|------|---------|------|
| 用户偏好 | MongoDB `user_preferences` | 保存用户个性化设置（语言、引用格式等） |
| 会话事实 | MongoDB `session_facts` | Worker 间共享事实，防止逻辑矛盾 |
| 策略库 | MongoDB `strategies` | Hermes 进化策略，跨会话复用 |

---

## 技术栈

| 类别 | 技术 | 版本 |
|------|------|------|
| Web 框架 | FastAPI | 0.135+ |
| 状态机 | LangGraph | 1.1.2+ |
| LLM 集成 | LangChain | 1.2.12+ |
| 数据库 | MongoDB (Motor) | 3.7.0+ |
| MCP 协议 | MCP | 0.1.0+ |
| 分词 | jieba | latest |
| 日志 | Loguru | 0.7.3+ |

---

## 开发指南

### 添加新的 Agent 节点

1. 在 `app/graph/` 下创建新的节点文件
2. 实现节点函数（接收 `ResearchState`，返回 `Dict[str, Any]`）
3. 在 `graph_builder.py` 中注册节点和边

```python
# 1. 导入节点
from .my_node import my_node

# 2. 注册节点
workflow.add_node("my_node", my_node)

# 3. 添加边
workflow.add_edge("previous_node", "my_node")
workflow.add_edge("my_node", "next_node")
```

### 添加新的进化策略

在 `app/hermes/query_evolver.py` 中添加策略函数：

```python
async def my_new_strategy(query: str, language: str) -> List[str]:
    """我的新策略"""
    # 实现策略逻辑
    return candidates

# 在 evolve_query() 的策略列表中添加
strategy_funcs.append(("my_strategy", my_new_strategy))
```

### 添加新的 MCP 工具

1. 在 `app/mcp_servers/` 下创建新的服务器
2. 实现 MCP 协议接口
3. 在 `ToolRegistry` 中注册

---

## 常见问题

### Q: 支持哪些 LLM 提供商？

A: 支持任何 OpenAI 兼容接口的 LLM 提供商，包括：
- SiliconFlow
- 阿里云 DashScope
- OpenAI
- 其他兼容 OpenAI API 的服务

### Q: 如何调整 Worker 并行数量？

A: Worker 数量由 Planner 生成的 `sub_tasks` 数量决定。可在 Planner 的 prompt 中调整章节数量要求。

### Q: Hermes 策略库如何清理？

A: 直接操作 MongoDB 的 `strategies` 集合：

```python
# 清理所有策略
db.strategies.delete_many({})

# 清理低质量策略（quality_gain < 0.2）
db.strategies.delete_many({"quality_gain": {"$lt": 0.2}})
```

---

## 许可证

MIT License

---

## 贡献

欢迎提交 Issue 和 Pull Request！

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 提交 Pull Request
