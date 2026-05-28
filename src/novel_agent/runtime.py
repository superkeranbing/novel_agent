from __future__ import annotations

from functools import lru_cache
from typing import Iterator

from novel_agent.config import get_default_model, get_workspace_root
from novel_agent.schemas import AgentExecutionResult
from novel_agent.service import NovelAgentService, PlanAndExecuteNovelAgent
from novel_agent.storage import NovelStorage


class StreamEvent:
    def __init__(self, event: str, data: dict) -> None:
        self.event = event
        self.data = data


class AppRuntime:
    def __init__(self, storage: NovelStorage, workflow: NovelAgentService):
        self.storage = storage
        self.workflow = workflow

    def agent(self, session_id: str = "default") -> PlanAndExecuteNovelAgent:
        return PlanAndExecuteNovelAgent(
            storage=self.storage,
            workflow=self.workflow,
            session_id=session_id,
        )

    def execute(self, message: str, session_id: str) -> AgentExecutionResult:
        return self.agent(session_id).handle_user_input(message)

    def stream_execute(self, message: str, session_id: str) -> Iterator[StreamEvent]:
        yield StreamEvent("status", {"message": "已收到请求，正在处理..."})
        yield StreamEvent("status", {"message": "Agent 正在生成回复..."})

        result = self.execute(message, session_id)

        for chunk in _iter_text_chunks(result.message):
            yield StreamEvent("chunk", {"text": chunk})

        data = result.model_dump()
        yield StreamEvent("session", data["session"])
        yield StreamEvent("plan", data["plan"])
        yield StreamEvent("done", {"ok": True})


def _iter_text_chunks(text: str, chunk_size: int = 80) -> Iterator[str]:
    for start in range(0, len(text), chunk_size):
        yield text[start : start + chunk_size]


@lru_cache(maxsize=1)
def get_runtime() -> AppRuntime:
    from novel_agent.chains import NovelChains
    from novel_agent.embeddings import build_embeddings
    from novel_agent.memory import LongTermMemoryManager

    storage = NovelStorage(get_workspace_root())
    embeddings = build_embeddings()
    memory_manager = LongTermMemoryManager(storage=storage, embeddings=embeddings)
    chains = NovelChains(get_default_model())
    workflow = NovelAgentService(
        storage=storage,
        memory_manager=memory_manager,
        chains=chains,
    )
    return AppRuntime(storage=storage, workflow=workflow)
