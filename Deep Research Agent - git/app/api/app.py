"""
FastAPI 应用入口

启动方式：uvicorn app.api.app:app --reload --port 8000

职责：
1. 创建 FastAPI 实例
2. 注册路由
3. 管理生命周期（启动时初始化，关闭时清理资源）
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router
from app.core.logger import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理。

    启动时：初始化工具注册表（MCP Server 连接等）
    关闭时：清理资源（断开 MCP 连接等）
    """
    # === 启动 ===
    logger.info("Deep Research Agent 启动中...")

    # 预初始化工具注册表（可选，也可以懒加载）
    try:
        from app.tools.registry import get_registry
        registry = await get_registry()
        logger.info(f"工具注册表已就绪，MCP 工具数: {len(registry.get_openai_tools())}")
    except Exception as e:
        logger.warning(f"工具注册表初始化失败（运行时按需重试）: {e}")

    yield  # 应用运行中

    # === 关闭 ===
    logger.info("Deep Research Agent 关闭中...")
    try:
        from app.tools.registry import get_registry
        registry = await get_registry()
        await registry.cleanup()
        logger.info("工具注册表已清理")
    except Exception:
        pass


# 创建 FastAPI 实例
app = FastAPI(
    title="Deep Research Agent",
    description="AI 深度调研与长研报生成智能体",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS 配置（允许前端跨域访问）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制为具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(router)


@app.get("/")
async def root():
    """健康检查"""
    return {"status": "ok", "service": "Deep Research Agent"}
