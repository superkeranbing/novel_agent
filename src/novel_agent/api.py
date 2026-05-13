from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from novel_agent.chains import NovelChains
from novel_agent.config import get_default_model, get_workspace_root
from novel_agent.memory import LongTermMemoryManager
from novel_agent.service import NovelAgentService
from novel_agent.storage import NovelStorage


class InitNovelRequest(BaseModel):
    novel_name: str = Field(description="小说名")


class ChapterOutlineRequest(BaseModel):
    novel_name: str = Field(description="小说名")
    chapter_id: str = Field(description="章节 ID，例如 ch001")
    outline: str = Field(description="章节大纲原文")


def build_init_service() -> NovelAgentService:
    storage = NovelStorage(get_workspace_root())
    memory_manager = LongTermMemoryManager(storage=storage, embeddings=None)
    return NovelAgentService(storage=storage, memory_manager=memory_manager)


def build_full_service() -> NovelAgentService:
    from novel_agent.embeddings import build_embeddings

    storage = NovelStorage(get_workspace_root())
    embeddings = build_embeddings()
    memory_manager = LongTermMemoryManager(storage=storage, embeddings=embeddings)
    chains = NovelChains(get_default_model())
    return NovelAgentService(storage=storage, memory_manager=memory_manager, chains=chains)


app = FastAPI(
    title="Novel Agent API",
    version="0.1.0",
    description="LangChain + Milvus 小说生成 Agent",
)


@app.get("/health")
def health() -> dict[str, object]:
    try:
        storage = NovelStorage(get_workspace_root())
        memory_manager = LongTermMemoryManager(storage=storage, embeddings=None)
        probe_name = "__healthcheck__"
        return {
            "status": "ok",
            "workspace_root": str(get_workspace_root()),
            "milvus": memory_manager.check_connection(probe_name),
            "model": get_default_model(),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/novels/init")
def init_novel(request: InitNovelRequest) -> dict[str, object]:
    try:
        service = build_init_service()
        return service.init_novel(request.novel_name)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/novels/ingest-outline")
def ingest_outline(request: ChapterOutlineRequest) -> dict[str, object]:
    try:
        service = build_full_service()
        return service.ingest_outline(
            novel_name=request.novel_name,
            chapter_id=request.chapter_id,
            outline=request.outline,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/novels/write-chapter")
def write_chapter(request: ChapterOutlineRequest) -> dict[str, object]:
    try:
        service = build_full_service()
        return service.write_chapter(
            novel_name=request.novel_name,
            chapter_id=request.chapter_id,
            outline=request.outline,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
