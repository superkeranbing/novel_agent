from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from novel_agent.config import get_default_model, get_workspace_root
from novel_agent.runtime import get_runtime
from novel_agent.service import NovelAgentService, PlanAndExecuteNovelAgent
from novel_agent.storage import NovelStorage


class InitNovelRequest(BaseModel):
    novel_name: str = Field(description="小说名")


class ChapterOutlineRequest(BaseModel):
    novel_name: str = Field(description="小说名")
    chapter_id: str = Field(description="章节 ID，例如 ch001")
    outline: str = Field(description="章节大纲原文")


class AgentTextRequest(BaseModel):
    message: str = Field(description="用户输入的自然语言消息")
    session_id: str = Field(default="default", description="会话 ID，用于多用户状态隔离")


def _sse_event(event: str, data: object) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def build_init_service() -> NovelAgentService:
    from novel_agent.memory import LongTermMemoryManager

    storage = NovelStorage(get_workspace_root())
    memory_manager = LongTermMemoryManager(storage=storage, embeddings=None)
    return NovelAgentService(storage=storage, memory_manager=memory_manager)


def build_full_service() -> NovelAgentService:
    from novel_agent.chains import NovelChains
    from novel_agent.embeddings import build_embeddings
    from novel_agent.memory import LongTermMemoryManager

    storage = NovelStorage(get_workspace_root())
    embeddings = build_embeddings()
    memory_manager = LongTermMemoryManager(storage=storage, embeddings=embeddings)
    chains = NovelChains(get_default_model())
    return NovelAgentService(storage=storage, memory_manager=memory_manager, chains=chains)


def build_agent(session_id: str = "default") -> PlanAndExecuteNovelAgent:
    service = build_full_service()
    return PlanAndExecuteNovelAgent(storage=service.storage, workflow=service, session_id=session_id)


def _execute_agent_request(message: str, session_id: str) -> dict[str, object]:
    result = get_runtime().execute(message, session_id)
    return result.model_dump()


def _execute_agent_stream_request(message: str, session_id: str) -> StreamingResponse:
    def event_stream() -> Iterator[str]:
        try:
            for event in get_runtime().stream_execute(message, session_id):
                yield _sse_event(event.event, event.data)
        except Exception as exc:
            yield _sse_event("error", {"detail": str(exc)})
            yield _sse_event("done", {"ok": False})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


app = FastAPI(
    title="Novel Agent API",
    version="0.3.0",
    description="LangChain + Milvus 小说生成 Agent",
)

# 挂载静态文件（前端页面）。
_static_dir = Path(__file__).resolve().parent.parent.parent / "static"
if _static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


@app.get("/")
def root() -> RedirectResponse:
    return RedirectResponse(url="/static/index.html")


@app.get("/health")
def health() -> dict[str, object]:
    try:
        runtime = get_runtime()
        probe_name = "__healthcheck__"
        return {
            "status": "ok",
            "workspace_root": str(get_workspace_root()),
            "milvus": runtime.workflow.memory_manager.check_connection(probe_name),
            "model": get_default_model(),
            "session_state_path": str(runtime.storage.session_state_path()),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/novels/init")
def init_novel(request: InitNovelRequest) -> dict[str, object]:
    try:
        runtime = get_runtime()
        return runtime.workflow.init_novel(request.novel_name)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/novels/ingest-outline")
def ingest_outline(request: ChapterOutlineRequest) -> dict[str, object]:
    try:
        runtime = get_runtime()
        return runtime.workflow.ingest_outline(
            novel_name=request.novel_name,
            chapter_id=request.chapter_id,
            outline=request.outline,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/novels/write-chapter")
def write_chapter(request: ChapterOutlineRequest) -> dict[str, object]:
    try:
        runtime = get_runtime()
        return runtime.workflow.write_chapter(
            novel_name=request.novel_name,
            chapter_id=request.chapter_id,
            outline=request.outline,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/agent/execute")
def execute_agent(request: AgentTextRequest) -> dict[str, object]:
    try:
        return _execute_agent_request(request.message, request.session_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/agent/execute-stream")
def execute_agent_stream(request: AgentTextRequest) -> StreamingResponse:
    return _execute_agent_stream_request(request.message, request.session_id)


@app.post("/agent/chat")
def chat_agent(request: AgentTextRequest) -> dict[str, object]:
    try:
        return _execute_agent_request(request.message, request.session_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/agent/chat-stream")
def chat_agent_stream(request: AgentTextRequest) -> StreamingResponse:
    return _execute_agent_stream_request(request.message, request.session_id)
