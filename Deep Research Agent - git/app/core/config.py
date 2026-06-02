"""
Deep Research Agent 全局配置管理
基于 dataclass + 环境变量，提供类型安全的配置加载
"""
from dataclasses import dataclass  # 导入 dataclass 装饰器，自动生成 __init__、__repr__ 等方法
from dotenv import load_dotenv  # 导入 .env 文件加载器，用于读取环境变量
import os  # 导入操作系统接口模块，用于获取环境变量


load_dotenv()  # 加载项目根目录下的 .env 文件，将其中的键值对注入到环境变量中


@dataclass  # 自动生成 __init__ 构造函数，无需手动写 def __init__(self, ...)
class LLMConfig:
    """大语言模型配置"""
    default_model: str  # 默认使用的模型名称，如 "qwen-plus"
    api_key: str  # API 密钥，用于调用大模型服务
    base_url: str  # API 基础地址，兼容 OpenAI 格式的接口
    temperature: float  # 温度参数，控制输出随机性（0=确定性，1=创造性）


@dataclass  # 同上，自动生成构造函数
class MongoConfig:
    """MongoDB 配置"""
    url: str  # MongoDB 连接字符串，如 "mongodb://localhost:27017"
    db_name: str  # 数据库名称，用于隔离不同项目的数据


@dataclass  # 同上
class MCPConfig:
    """MCP 工具服务器配置"""
    timeout_seconds: int  # MCP 请求超时时间（秒），防止工具调用无限阻塞
    max_retries: int  # 最大重试次数，网络失败时自动重试
    # Web Search
    websearch_provider: str  # 搜索引擎提供商名称，如 "tavily"
    websearch_api_key: str  # 搜索引擎 API 密钥
    websearch_max_results: int  # 单次搜索返回的最大结果数
    # Ref Server
    dblp_base_url: str  # DBLP 学术搜索 API 基础地址（计算机科学文献库）
    arxiv_base_url: str  # arXiv 论文 API 基础地址（预印本论文库）


@dataclass  # 同上
class SecurityConfig:
    """安全配置"""
    max_tool_retry_count: int  # 工具执行失败时的最大重试次数，防止无限循环
    token_budget_limit: int  # 单次对话的 Token 预算上限，防止上下文过长导致费用失控


@dataclass  # 同上
class LogConfig:
    """日志配置"""
    console_enable: bool  # 是否启用控制台日志输出
    console_level: str  # 控制台日志级别，如 "DEBUG"、"INFO"、"WARNING"、"ERROR"
    file_enable: bool  # 是否启用文件日志输出（将日志写入磁盘文件）
    file_level: str  # 文件日志级别，通常比控制台级别更低以保留更多细节
    file_retention: str  # 日志文件保留时长，如 "7 days"，过期自动清理


class Settings:
    """全局配置管理类 — 单例模式，整个项目共享一个配置实例"""

    def __init__(self):
        # 初始化 LLM 配置：优先使用 SiliconFlow 环境变量，回退到通用 OpenAI 环境变量
        self.llm = LLMConfig(
            default_model=os.getenv("SILICONFLOW_MODEL") or os.getenv("LLM_DEFAULT_MODEL", "qwen-plus"),  # 优先取 SILICONFLOW_MODEL，不存在则用 LLM_DEFAULT_MODEL，默认 "qwen-plus"
            api_key=os.getenv("SILICONFLOW_API_KEY") or os.getenv("OPENAI_API_KEY", ""),  # 优先取 SiliconFlow 密钥，回退到 OPENAI_API_KEY
            base_url=os.getenv("SILICONFLOW_BASE_URL") or os.getenv("OPENAI_BASE_URL",  # 优先取 SiliconFlow 地址，回退到 OpenAI 地址
                                                                     "https://dashscope.aliyuncs.com/compatible-mode/v1"),  # 默认使用阿里云 DashScope 兼容接口
            temperature=float(os.getenv("LLM_DEFAULT_TEMPERATURE", "0.1"))  # 从环境变量读取温度参数，转为浮点数，默认 0.1（低随机性）
        )

        # 初始化 MongoDB 配置
        self.mongo = MongoConfig(
            url=os.getenv("MONGO_URL", "mongodb://localhost:27017"),  # 读取 MongoDB 连接地址，默认本地 27017 端口
            db_name=os.getenv("MONGO_DB_NAME", "deep_research_agent")  # 读取数据库名称，默认 "deep_research_agent"
        )

        # 初始化 MCP 工具服务器配置
        self.mcp = MCPConfig(
            timeout_seconds=int(os.getenv("MCP_TIMEOUT_SECONDS", "30")),  # 读取超时时间，转为整数，默认 30 秒
            max_retries=int(os.getenv("MCP_MAX_RETRIES", "3")),  # 读取重试次数，转为整数，默认 3 次
            websearch_provider=os.getenv("MCP_WEBSEARCH_PROVIDER", "tavily"),  # 读取搜索引擎提供商，默认 "tavily"
            websearch_api_key=os.getenv("MCP_WEBSEARCH_API_KEY", ""),  # 读取搜索 API 密钥，默认为空
            websearch_max_results=int(os.getenv("MCP_WEBSEARCH_MAX_RESULTS", "5")),  # 读取最大搜索结果数，转为整数，默认 5 条
            dblp_base_url=os.getenv("DBLP_BASE_URL", "https://dblp.org/search/publ/api"),  # 读取 DBLP API 地址，默认官方地址
            arxiv_base_url=os.getenv("ARXIV_BASE_URL", "http://export.arxiv.org/api/query"),  # 读取 arXiv API 地址，默认官方地址
        )

        # 初始化安全配置
        self.security = SecurityConfig(
            max_tool_retry_count=int(os.getenv("MAX_TOOL_RETRY_COUNT", "3")),  # 读取工具重试次数，转为整数，默认 3 次
            token_budget_limit=int(os.getenv("TOKEN_BUDGET_LIMIT", "32768")),  # 读取 Token 预算上限，转为整数，默认 32768
        )

        # 初始化日志配置
        self.log = LogConfig(
            console_enable=os.getenv("LOG_CONSOLE_ENABLE", "True").lower() == "true",  # 读取是否启用控制台日志，转为小写后比较，默认启用
            console_level=os.getenv("LOG_CONSOLE_LEVEL", "INFO"),  # 读取控制台日志级别，默认 "INFO"
            file_enable=os.getenv("LOG_FILE_ENABLE", "True").lower() == "true",  # 读取是否启用文件日志，转为小写后比较，默认启用
            file_level=os.getenv("LOG_FILE_LEVEL", "INFO"),  # 读取文件日志级别，默认 "INFO"
            file_retention=os.getenv("LOG_FILE_RETENTION", "7 days")  # 读取日志保留时长，默认 "7 days"
        )


settings = Settings()  # 创建全局单例实例，项目中其他模块通过 from app.core.config import settings 导入使用
