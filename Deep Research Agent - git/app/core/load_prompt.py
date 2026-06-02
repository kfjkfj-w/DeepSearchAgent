"""
Prompt 加载与渲染工具
基于 Jinja2 模板引擎，支持从 prompts/ 目录加载 .prompt 文件并渲染变量
"""
from jinja2 import Template

from app.core.path_utils import PROJECT_ROOT
from app.core.logger import logger


def load_prompt(name: str, **kwargs) -> str:
    """
    加载提示词文件并使用 Jinja2 渲染变量
    
    :param name: 提示词文件名（不带 .prompt 后缀），如 paper_review
    :param kwargs: 需渲染的变量键值对
    :return: 渲染后的提示词字符串
    :raises FileNotFoundError: 提示词文件不存在时抛出
    """
    prompt_path = PROJECT_ROOT / "prompts" / f"{name}.prompt"

    if not prompt_path.exists():
        raise FileNotFoundError(f"提示词文件不存在：{prompt_path.absolute()}")

    raw_prompt = prompt_path.read_text(encoding="utf-8")

    if kwargs:
        template = Template(raw_prompt)
        rendered_prompt = template.render(**kwargs)
        logger.debug(f"提示词渲染成功，替换变量：{list(kwargs.keys())}")
        return rendered_prompt

    return raw_prompt
