"""
Event Bus — SSE 事件总线

职责：管理研究任务的实时事件推送。

工作原理：
1. 前端调用 POST /research/start → 后端创建 research_id + 对应的事件队列
2. 后端启动图执行，各节点在关键步骤调用 emit() 发送事件
3. 前端调用 GET /research/stream/{research_id} → SSE 长连接，从队列读取事件
4. 图执行完毕 → 发送 done 事件 → 关闭连接

为什么用 asyncio.Queue：
- 每个 research_id 有一个独立的队列
- 生产者（图节点）往队列写事件
- 消费者（SSE 端点）从队列读事件
- asyncio.Queue 是协程安全的，不需要加锁
"""
import asyncio
import json
from typing import Dict, Any, Optional
from app.core.logger import logger


class EventBus:
    """SSE 事件总线 — 管理所有研究任务的事件队列"""

    def __init__(self):
        # research_id → asyncio.Queue 的映射
        self._queues: Dict[str, asyncio.Queue] = {}

    def create_channel(self, research_id: str) -> asyncio.Queue:
        """为某个研究任务创建事件通道"""
        queue: asyncio.Queue = asyncio.Queue()
        self._queues[research_id] = queue
        logger.debug(f"EventBus: 创建通道 {research_id}")
        return queue

    async def emit(self, research_id: str, event: str, data: dict):
        """发送事件到指定研究任务的通道"""
        queue = self._queues.get(research_id)
        if queue is None:
            logger.warning(f"EventBus: 通道 {research_id} 不存在，事件丢失")
            return

        event_data = {"event": event, "data": data}
        await queue.put(event_data)
        logger.debug(f"EventBus [{research_id}]: {event}")

    async def close(self, research_id: str):
        """关闭事件通道（发送结束信号）"""
        queue = self._queues.get(research_id)
        if queue:
            await queue.put(None)  # None 是结束信号
            logger.debug(f"EventBus: 关闭通道 {research_id}")

    def get_queue(self, research_id: str) -> Optional[asyncio.Queue]:
        """获取事件队列（SSE 端点用）"""
        return self._queues.get(research_id)

    def cleanup(self, research_id: str):
        """清理已完成的通道"""
        self._queues.pop(research_id, None)


# 全局单例
event_bus = EventBus()
