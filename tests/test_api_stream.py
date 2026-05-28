from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

pytest.importorskip("pydantic")
from novel_agent.api import _sse_event, app
from novel_agent.runtime import StreamEvent
from novel_agent.schemas import AgentAction, AgentExecutionResult, AgentPlan, AgentSessionState


def test_sse_event_serializes_utf8_json():
    event = _sse_event("chunk", {"text": "你好，天幕"})

    assert event == 'event: chunk\ndata: {"text": "你好，天幕"}\n\n'


def test_execute_agent_stream_emits_chunks_and_session(monkeypatch):
    class FakeRuntime:
        def execute(self, message: str, session_id: str) -> AgentExecutionResult:
            assert message == "当前状态"
            return AgentExecutionResult(
                message="当前小说：天幕之城",
                session=AgentSessionState(active_novel="天幕之城"),
                plan=AgentPlan(
                    rationale="测试",
                    steps=["返回状态"],
                    action=AgentAction(kind="show_status"),
                ),
            )

        def stream_execute(self, message: str, session_id: str):
            yield StreamEvent("status", {"message": "已收到请求，正在处理..."})
            yield StreamEvent("status", {"message": "Agent 正在生成回复..."})
            yield StreamEvent("chunk", {"text": "当前小说：天幕之城"})
            yield StreamEvent("session", {"active_novel": "天幕之城"})
            yield StreamEvent("plan", {"rationale": "测试", "steps": ["返回状态"], "action": {"kind": "show_status"}})
            yield StreamEvent("done", {"ok": True})

    monkeypatch.setattr("novel_agent.api.get_runtime", lambda: FakeRuntime())

    client = TestClient(app)
    response = client.post(
        "/agent/execute-stream",
        json={"message": "当前状态", "session_id": "stream-test"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: status" in response.text
    assert 'event: chunk\ndata: {"text": "当前小说：天幕之城"}' in response.text
    assert '"active_novel": "天幕之城"' in response.text
    assert 'event: done\ndata: {"ok": true}' in response.text
def test_chat_agent_alias_uses_same_runtime_path(monkeypatch):
    class FakeRuntime:
        def execute(self, message: str, session_id: str) -> AgentExecutionResult:
            assert message == "hello"
            assert session_id == "chat-test"
            return AgentExecutionResult(
                message="natural reply",
                session=AgentSessionState(active_novel="天幕之城"),
                plan=AgentPlan(
                    rationale="chat",
                    steps=["reply"],
                    action=AgentAction(kind="unknown"),
                ),
            )

    monkeypatch.setattr("novel_agent.api.get_runtime", lambda: FakeRuntime())

    client = TestClient(app)
    response = client.post(
        "/agent/chat",
        json={"message": "hello", "session_id": "chat-test"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["message"] == "natural reply"
    assert body["session"]["active_novel"] == "天幕之城"
