"""
API 路由 — 研究任务的 HTTP 接口

三个核心接口：
1. POST /research/start   — 启动研究任务
2. GET  /research/stream/{research_id} — SSE 实时事件流
3. GET  /research/report/{research_id} — 获取最终研报
"""
import asyncio
import uuid
import json
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from app.api.schemas import ResearchRequest, ResearchResponse, ReportResponse
from app.api.event_bus import event_bus
from app.core.logger import logger

router = APIRouter(prefix="/research", tags=["research"])

# 存储已完成的研究结果（生产环境用 MongoDB，这里用内存）
_results: dict = {}


@router.post("/start", response_model=ResearchResponse)
async def start_research(request: ResearchRequest):
    """
    启动研究任务。

    流程：
    1. 生成 research_id
    2. 创建 SSE 事件通道
    3. 后台启动图执行（不阻塞 HTTP 响应）
    4. 立即返回 research_id，前端用它订阅 SSE
    """
    research_id = f"res_{uuid.uuid4().hex[:8]}"

    # 创建事件通道
    event_bus.create_channel(research_id)

    # 后台启动图执行（不阻塞响应）
    asyncio.create_task(_run_graph(research_id, request))

    logger.info(f"研究任务已启动: {research_id} — {request.topic}")

    return ResearchResponse(research_id=research_id, status="started")


@router.get("/stream/{research_id}")
async def stream_events(research_id: str):
    """
    SSE 实时事件流。

    前端通过 EventSource 订阅此端点，实时接收研究进度。
    事件格式：
    - event: planner_done / worker_done / assembler_done / reviewer_done / done / error
    - data: JSON 字符串
    """
    queue = event_bus.get_queue(research_id)
    if queue is None:
        raise HTTPException(status_code=404, detail=f"研究任务 {research_id} 不存在")

    async def event_generator():
        """SSE 事件生成器"""
        try:
            while True:
                event = await queue.get()
                if event is None:
                    # 结束信号
                    yield f"event: done\ndata: {json.dumps({'status': 'completed'})}\n\n"
                    break
                yield f"event: {event['event']}\ndata: {json.dumps(event['data'], ensure_ascii=False)}\n\n"
        except asyncio.CancelledError:
            logger.info(f"SSE 连接断开: {research_id}")
        finally:
            event_bus.cleanup(research_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/report/{research_id}", response_model=ReportResponse)
async def get_report(research_id: str):
    """获取已完成的研究报告"""
    result = _results.get(research_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"研究报告 {research_id} 不存在或尚未完成")
    return result


@router.get("/report/{research_id}/pdf")
async def download_pdf(research_id: str):
    """下载研究报告的 PDF 版本"""
    result = _results.get(research_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"研究报告 {research_id} 不存在或尚未完成")

    if not result.final_report:
        raise HTTPException(status_code=400, detail="研报内容为空，无法生成 PDF")

    from app.utils.pdf_converter import markdown_to_pdf, markdown_to_html

    pdf_bytes = await markdown_to_pdf(result.final_report, title=result.topic)

    if pdf_bytes:
        from fastapi.responses import Response
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f"attachment; filename={research_id}.pdf"},
        )
    else:
        # weasyprint 不可用，降级为返回 HTML
        from fastapi.responses import HTMLResponse
        html_str = markdown_to_html(result.final_report, title=result.topic)
        return HTMLResponse(content=html_str)


# ============================================================
# 内部函数：运行图并推送事件
# ============================================================

async def _run_graph(research_id: str, request: ResearchRequest):
    """
    后台执行研究任务的完整流程。

    在各关键节点发送 SSE 事件，前端据此展示进度。
    """
    from app.graph.graph_builder import build_graph

    try:
        # 发送开始事件
        await event_bus.emit(research_id, "started", {
            "topic": request.topic,
            "language": request.language,
        })

        graph = build_graph()

        initial_state = {
            "topic": request.topic,
            "research_id": research_id,
            "language": request.language,
            "depth": request.depth,
        }

        # 执行图（这里会阻塞直到所有节点完成）
        result = await graph.ainvoke(initial_state)

        # 收集结果
        drafts = result.get("chapter_drafts", [])
        total_words = sum(d.word_count for d in drafts)
        total_citations = sum(len(d.citations) for d in drafts)

        report_response = ReportResponse(
            research_id=research_id,
            topic=request.topic,
            final_report=result.get("final_report"),
            review_notes=result.get("review_notes"),
            hallucination_flags=result.get("hallucination_flags", []),
            chapter_count=len(drafts),
            total_words=total_words,
            total_citations=total_citations,
            status="completed",
        )

        # 存储结果
        _results[research_id] = report_response

        # 发送完成事件
        await event_bus.emit(research_id, "completed", {
            "chapter_count": len(drafts),
            "total_words": total_words,
            "total_citations": total_citations,
        })

        logger.info(f"研究任务完成: {research_id} — {total_words} 字，{total_citations} 条引用")

    except Exception as e:
        logger.error(f"研究任务失败: {research_id} — {e}")
        await event_bus.emit(research_id, "error", {"error": str(e)})

    finally:
        # 关闭事件通道
        await event_bus.close(research_id)
