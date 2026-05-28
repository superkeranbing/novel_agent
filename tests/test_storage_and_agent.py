from __future__ import annotations

from novel_agent.schemas import AgentAction, AgentPlan, AgentSessionState, PendingChapterReview
from novel_agent.service import NovelAgentService, PlanAndExecuteNovelAgent, _chinese_numeral_to_int
from novel_agent.storage import NovelStorage, chapter_sort_key, safe_collection_prefix, slugify


def make_agent(tmp_path):
    storage = NovelStorage(tmp_path)
    workflow = NovelAgentService(storage=storage)
    return PlanAndExecuteNovelAgent(storage=storage, workflow=workflow), storage


def test_slugify_and_safe_collection_prefix_are_stable():
    assert slugify(" 天幕 之城! ") == "天幕-之城"
    assert slugify("!!!") == "novel"

    prefix = safe_collection_prefix("123 天幕之城!")
    assert prefix.startswith("novel_123_")
    assert prefix == safe_collection_prefix("123 天幕之城!")


def test_chapter_sort_key_supports_ch001_and_chinese_style_ids():
    values = ["番外", "ch010", "第十章", "ch001"]
    assert sorted(values, key=chapter_sort_key) == ["ch001", "ch010", "番外", "第十章"]


def test_init_novel_writes_default_worldview(tmp_path):
    storage = NovelStorage(tmp_path)
    storage.init_novel("天幕之城")

    worldview = storage.load_worldview_markdown("天幕之城")
    assert "# 天幕之城" in worldview
    assert "## 故事核心" in worldview
    assert "## 悬念与伏笔" in worldview
    assert "待补充" in worldview


def test_session_state_round_trip(tmp_path):
    storage = NovelStorage(tmp_path)
    state = AgentSessionState(
        active_novel="天幕之城",
        pending_review=PendingChapterReview(
            novel_name="天幕之城",
            chapter_id="ch001",
            outline="主角入城。",
        ),
    )

    storage.save_session_state(state, session_id="alice")
    loaded = storage.load_session_state(session_id="alice")

    assert loaded == state


def test_chinese_numeral_to_int():
    assert _chinese_numeral_to_int("一") == 1
    assert _chinese_numeral_to_int("十") == 10
    assert _chinese_numeral_to_int("十一") == 11
    assert _chinese_numeral_to_int("二十") == 20
    assert _chinese_numeral_to_int("二十一") == 21
    assert _chinese_numeral_to_int("一百零二") == 102
    assert _chinese_numeral_to_int("两百三十") == 230


def test_heuristic_plan_recognizes_create_switch_and_chapters(tmp_path):
    agent, _storage = make_agent(tmp_path)
    empty_session = AgentSessionState()

    create_plan = agent._heuristic_plan("新建小说《天幕之城》", empty_session)
    assert create_plan.action.kind == "create_novel"
    assert create_plan.action.novel_name == "天幕之城"

    switch_plan = agent._heuristic_plan("打开小说《天幕之城》", empty_session)
    assert switch_plan.action.kind == "switch_novel"
    assert switch_plan.action.novel_name == "天幕之城"

    chapter_plan = agent._heuristic_plan("第一章：主角进入天幕之城", AgentSessionState(active_novel="天幕之城"))
    assert chapter_plan.action.kind == "generate_chapter"
    assert chapter_plan.action.chapter_id == "ch001"

    numeric_chapter_plan = agent._heuristic_plan("第1章：主角进入天幕之城", AgentSessionState(active_novel="天幕之城"))
    assert numeric_chapter_plan.action.chapter_id == "ch001"

    explicit_chapter_plan = agent._heuristic_plan("ch001 主角进入天幕之城", AgentSessionState(active_novel="天幕之城"))
    assert explicit_chapter_plan.action.chapter_id == "ch001"


def test_heuristic_plan_recognizes_status_lists_reset_and_review_choices(tmp_path):
    agent, _storage = make_agent(tmp_path)
    session = AgentSessionState(
        active_novel="天幕之城",
        pending_review=PendingChapterReview(
            novel_name="天幕之城",
            chapter_id="ch001",
            outline="主角入城。",
        ),
    )

    assert agent._heuristic_plan("当前状态", session).action.kind == "show_status"
    assert agent._heuristic_plan("小说列表", session).action.kind == "list_novels"
    assert agent._heuristic_plan("清空会话", session).action.kind == "reset_session"
    assert agent._heuristic_plan("需要", session).action.kind == "regenerate_chapter"
    assert agent._heuristic_plan("不需要", session).action.kind == "approve_chapter"
    assert agent._heuristic_plan("通过", session).action.kind == "approve_chapter"


def test_handle_user_input_uses_natural_language_reply_for_unknown_intent(tmp_path):
    storage = NovelStorage(tmp_path)

    class FakeChains:
        def plan_user_request(self, user_input: str, active_novel: str | None, pending_review_summary: str) -> AgentPlan:
            return AgentPlan(
                rationale="fallback",
                steps=[],
                action=AgentAction(kind="unknown"),
            )

        def respond_to_user(self, user_input: str, active_novel: str | None, pending_review_summary: str) -> str:
            assert user_input == "hello"
            assert active_novel is None
            assert pending_review_summary == "无"
            return "Hi, I can chat naturally."

    workflow = NovelAgentService(storage=storage, memory_manager=object(), chains=FakeChains())
    agent = PlanAndExecuteNovelAgent(storage=storage, workflow=workflow)

    result = agent.handle_user_input("hello")

    assert result.plan.action.kind == "unknown"
    assert result.message == "Hi, I can chat naturally."
