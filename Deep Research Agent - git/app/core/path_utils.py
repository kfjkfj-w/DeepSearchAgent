"""
项目路径管理工具
负责定位项目根目录，提供统一的路径推导逻辑
"""
import os
from pathlib import Path


def get_project_root(identifier: str = ".env") -> Path:
    """
    递归查找项目根目录标识文件
    
    查找策略：
    1. 优先读取环境变量 PROJECT_ROOT（生产环境）
    2. 从当前文件所在目录向上递归查找标识文件（开发环境）
    
    :param identifier: 根目录标识文件名，默认 .env
    :return: 项目根目录的绝对路径
    :raises FileNotFoundError: 未找到标识文件且环境变量未配置
    """
    env_root = os.getenv("PROJECT_ROOT")
    if env_root and Path(env_root).absolute().exists():
        return Path(env_root).absolute()

    current_dir = Path(__file__).absolute().parent
    while current_dir != current_dir.parent:
        if (current_dir / identifier).exists():
            return current_dir
        current_dir = current_dir.parent

    raise FileNotFoundError(f"未找到项目根目录标识「{identifier}」，且环境变量 PROJECT_ROOT 未配置")


PROJECT_ROOT = get_project_root(".env")
