from __future__ import annotations

import pytest

from novel_agent.runtime import AppRuntime, StreamEvent, _iter_text_chunks, get_runtime
from novel_agent.schemas import AgentExecutionResult, AgentPlan, AgentSessionState
from novel_agent.service import NovelAgentService
from novel_agent.storage import NovelStorage


def test_iter_text_chunks_splits_text():
    text = "a" * 200
    chunks = list(_iter_text_chunks(text, chunk_size=80))
    assert len(chunks) == 3
    assert chunks[0] == "a" * 80
    assert chunks[1] == "a" * 80
    assert chunks[2] == "a" * 40


def test_stream_event_holds_data():
    event = StreamEvent("chunk", {"text": "hello"})
    assert event.event == "chunk"
    assert event.data == {"text": "hello"}


def test_app_runtime_execute_delegates_to_agent(monkeypatch, tmp_path):
    storage = NovelStorage(tmp_path)
    workflow = NovelAgentService(storage=storage)
    runtime = AppRuntime(storage=storage, workflow=workflow)

    class FakeAgent:
        def handle_user_input(self, message: str) -> AgentExecutionResult:
            return AgentExecutionResult(
                message="ok",
                session=AgentSessionState(active_novel="test"),
                plan=AgentPlan(rationale="test", steps=["test"], action={"kind": "unknown"}),
            )

    monkeypatch.setattr(runtime, "agent", lambda session_id="default": FakeAgent())
    result = runtime.execute("hello", "sess-1")
    assert result.message == "ok"
    assert result.session.active_novel == "test"


def test_app_runtime_stream_execute_yields_events(monkeypatch, tmp_path):
    storage = NovelStorage(tmp_path)
    workflow = NovelAgentService(storage=storage)
    runtime = AppRuntime(storage=storage, workflow=workflow)

    class FakeAgent:
        def handle_user_input(self, message: str) -> AgentExecutionResult:
            return AgentExecutionResult(
                message="result",
                session=AgentSessionState(),
                plan=AgentPlan(rationale="r", steps=["s"], action={"kind": "unknown"}),
            )

    monkeypatch.setattr(runtime, "agent", lambda session_id="default": FakeAgent())
    events = list(runtime.stream_execute("hello", "sess-1"))

    event_names = [e.event for e in events]
    assert event_names == ["status", "status", "chunk", "session", "plan", "done"]


def test_get_runtime_is_cached():
    pytest.importorskip("langchain_core")
    runtime1 = get_runtime()
    runtime2 = get_runtime()
    assert runtime1 is runtime2
