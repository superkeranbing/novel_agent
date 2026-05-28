from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from novel_agent.schemas import (
    AgentExecutionResult,
    AgentPlan,
    AgentSessionState,
    PendingChapterReview,
)
from novel_agent.storage import NovelStorage

if TYPE_CHECKING:
    from novel_agent.memory import LongTermMemoryManager


class NovelAgentService:
    def __init__(
        self,
        storage: NovelStorage,
        memory_manager: LongTermMemoryManager | None = None,
        chains: object | None = None,
    ):
        self.storage = storage
        self.memory_manager = memory_manager
        self.chains = chains

    def init_novel(self, novel_name: str) -> dict[str, str]:
        self.storage.init_novel(novel_name)
        if self.memory_manager is None:
            return {"novel_dir": str(self.storage.novel_dir(novel_name))}
        result = self.memory_manager.init_project(novel_name)
        result["novel_dir"] = str(self.storage.novel_dir(novel_name))
        return result

    def ingest_outline(self, novel_name: str, chapter_id: str, outline: str) -> dict:
        self._ensure_full_stack()
        self._ensure_novel_exists(novel_name)
        return self.memory_manager.store_outline(novel_name, chapter_id, outline)

    def write_chapter(self, novel_name: str, chapter_id: str, outline: str) -> dict:
        self._ensure_full_stack()
        self._ensure_novel_exists(novel_name)

        try:
            return self._write_chapter_full_context(novel_name, chapter_id, outline)
        except Exception as exc:
            if "context length" not in str(exc).lower():
                raise
            return self._write_chapter_compact_context(novel_name, chapter_id, outline)

    def read_chapter(self, novel_name: str, chapter_id: str) -> str:
        self._ensure_novel_exists(novel_name)
        return self.storage.load_chapter_content(novel_name, chapter_id)

    def next_chapter_id(self, novel_name: str) -> str:
        self._ensure_novel_exists(novel_name)
        return self.storage.next_chapter_id(novel_name)

    def _ensure_full_stack(self) -> None:
        if self.memory_manager is None or self.chains is None:
            raise RuntimeError("未完成 LLM 与长期记忆模块初始化。")

    def _ensure_novel_exists(self, novel_name: str) -> None:
        if not self.storage.exists(novel_name):
            raise FileNotFoundError(
                f"小说项目不存在：{novel_name}。请先执行 `novel-agent init \"{novel_name}\"`。"
            )

    @staticmethod
    def _trim_text(text: str, max_chars: int) -> str:
        content = text.strip()
        if len(content) <= max_chars:
            return content
        return content[:max_chars].rstrip() + "\n\n[已为控制上下文长度省略后续内容]"

    def _write_chapter_full_context(self, novel_name: str, chapter_id: str, outline: str) -> dict:
        outline_store_result = self.memory_manager.store_outline(novel_name, chapter_id, outline)
        worldview_markdown = self._trim_text(self.memory_manager.load_worldview(novel_name), 2500)
        prior_outline_history = self._trim_text(
            self.memory_manager._format_previous_outlines(novel_name, chapter_id),
            1800,
        )
        retrieval_plan = self.chains.plan_retrieval(
            chapter_id=chapter_id,
            outline=self._trim_text(outline, 1800),
            worldview_markdown=worldview_markdown,
            prior_outline_history=prior_outline_history,
        )
        retrieved_context = self.memory_manager.build_retrieved_context(
            novel_name=novel_name,
            chapter_id=chapter_id,
            outline=outline,
            retrieval_plan=retrieval_plan,
        )
        draft = self.chains.write_chapter(
            chapter_id=chapter_id,
            outline=self._trim_text(outline, 1800),
            worldview_markdown=self._trim_text(retrieved_context.worldview_markdown, 2500),
            prior_outline_history=self._trim_text(retrieved_context.prior_outline_history, 1800),
            exact_character_cards=self._trim_text(retrieved_context.exact_character_cards, 2200),
            related_outline_chunks=self._trim_text(retrieved_context.related_outline_chunks, 2200),
            related_chapter_chunks=self._trim_text(retrieved_context.related_chapter_chunks, 2600),
            writing_focus=self._trim_text("\n".join(retrieved_context.retrieval_plan.writing_focus), 800),
        )
        final_markdown = f"# {draft.title}\n\n{draft.content.strip()}\n"
        chapter_store_result = self.memory_manager.store_chapter(
            novel_name=novel_name,
            chapter_id=chapter_id,
            content=final_markdown,
        )
        memory_update = self.chains.update_memories(
            chapter_id=chapter_id,
            outline=self._trim_text(outline, 1800),
            chapter_content=self._trim_text(final_markdown, 4500),
            worldview_markdown=self._trim_text(retrieved_context.worldview_markdown, 2500),
            known_character_cards=self._trim_text(retrieved_context.exact_character_cards, 2200),
        )
        worldview_path = self.memory_manager.save_worldview(
            novel_name,
            memory_update.worldview_markdown,
        )
        character_ids = self.memory_manager.upsert_characters(
            novel_name,
            memory_update.characters,
        )
        return {
            "title": draft.title,
            "outline_storage": outline_store_result,
            "chapter_storage": chapter_store_result,
            "worldview_path": str(worldview_path),
            "updated_characters": [character.name for character in memory_update.characters],
            "character_vector_ids": character_ids,
            "retrieval_plan": retrieval_plan.model_dump(),
        }

    def _write_chapter_compact_context(self, novel_name: str, chapter_id: str, outline: str) -> dict:
        outline_store_result = self.memory_manager.store_outline(novel_name, chapter_id, outline)
        worldview_markdown = self._trim_text(self.memory_manager.load_worldview(novel_name), 1200)
        prior_outline_history = self._trim_text(
            self.memory_manager._format_previous_outlines(novel_name, chapter_id),
            600,
        )
        draft = self.chains.write_chapter(
            chapter_id=chapter_id,
            outline=self._trim_text(outline, 1200),
            worldview_markdown=worldview_markdown,
            prior_outline_history=prior_outline_history,
            exact_character_cards="",
            related_outline_chunks="",
            related_chapter_chunks="",
            writing_focus="聚焦当前章节主事件，保持与已有剧情一致。",
        )
        final_markdown = f"# {draft.title}\n\n{draft.content.strip()}\n"
        chapter_store_result = self.memory_manager.store_chapter(
            novel_name=novel_name,
            chapter_id=chapter_id,
            content=final_markdown,
        )
        try:
            memory_update = self.chains.update_memories(
                chapter_id=chapter_id,
                outline=self._trim_text(outline, 1200),
                chapter_content=self._trim_text(final_markdown, 2200),
                worldview_markdown=worldview_markdown,
                known_character_cards="",
            )
            worldview_path = self.memory_manager.save_worldview(
                novel_name,
                memory_update.worldview_markdown,
            )
            character_ids = self.memory_manager.upsert_characters(
                novel_name,
                memory_update.characters,
            )
            updated_characters = [character.name for character in memory_update.characters]
        except Exception:
            worldview_path = self.storage.worldview_path(novel_name)
            character_ids = []
            updated_characters = []

        return {
            "title": draft.title,
            "outline_storage": outline_store_result,
            "chapter_storage": chapter_store_result,
            "worldview_path": str(worldview_path),
            "updated_characters": updated_characters,
            "character_vector_ids": character_ids,
            "retrieval_plan": {
                "character_names": [],
                "chapter_queries": [],
                "outline_queries": [],
                "world_focus": [],
                "writing_focus": ["compact-context-fallback"],
            },
        }


class PlanAndExecuteNovelAgent:
    def __init__(self, storage: NovelStorage, workflow: NovelAgentService, session_id: str = "default"):
        self.storage = storage
        self.workflow = workflow
        self.session_id = session_id

    def handle_user_input(self, user_input: str) -> AgentExecutionResult:
        self.workflow._ensure_full_stack()
        session = self.storage.load_session_state(self.session_id)

        heuristic_plan = self._heuristic_plan(user_input, session)
        plan = heuristic_plan or self.workflow.chains.plan_user_request(
            user_input=user_input,
            active_novel=session.active_novel,
            pending_review_summary=self._pending_summary(session),
        )

        updated_session, message = self._execute_plan(plan, user_input, session)
        if plan.action.kind == "unknown":
            message = self._generate_chat_response(user_input, updated_session, message)
        self.storage.save_session_state(updated_session, self.session_id)
        return AgentExecutionResult(message=message, session=updated_session, plan=plan)

    def _execute_plan(
        self,
        plan: AgentPlan,
        user_input: str,
        session: AgentSessionState,
    ) -> tuple[AgentSessionState, str]:
        action = plan.action
        kind = action.kind

        if kind == "create_novel":
            novel_name = self._require_novel_name(action.novel_name, user_input)
            self.workflow.init_novel(novel_name)
            session.active_novel = novel_name
            session.pending_review = None
            return session, f"创建成功，当前正在编写《{novel_name}》。"

        if kind == "switch_novel":
            novel_name = self._require_novel_name(action.novel_name, user_input)
            if not self.storage.exists(novel_name):
                if action.create_if_missing:
                    self.workflow.init_novel(novel_name)
                    message = f"创建成功，当前正在编写《{novel_name}》。"
                else:
                    raise FileNotFoundError(f"小说《{novel_name}》不存在，请先新建。")
            else:
                message = f"切换成功，当前正在编写《{novel_name}》。"
            session.active_novel = novel_name
            session.pending_review = None
            return session, message

        if kind == "list_novels":
            novels = self.storage.list_novels()
            if not novels:
                return session, "当前还没有任何小说项目。"
            current = f"（当前：{session.active_novel}）" if session.active_novel else ""
            return session, "已有小说：\n- " + "\n- ".join(novels) + (f"\n{current}" if current else "")

        if kind == "reset_session":
            cleared = AgentSessionState()
            return cleared, "已清空当前会话状态。你可以重新选择或新建小说。"

        if kind == "show_status":
            current = session.active_novel or "暂无"
            pending = session.pending_review.chapter_id if session.pending_review else "无"
            return session, f"当前小说：{current}；待确认章节：{pending}。"

        if kind == "approve_chapter":
            pending = self._require_pending_review(session)
            session.pending_review = None
            return session, f"好的，《{pending.novel_name}》{pending.chapter_id}已通过。"

        if kind == "regenerate_chapter":
            pending = self._require_pending_review(session)
            self.workflow.write_chapter(
                novel_name=pending.novel_name,
                chapter_id=pending.chapter_id,
                outline=pending.outline,
            )
            content = self.workflow.read_chapter(pending.novel_name, pending.chapter_id)
            session.active_novel = pending.novel_name
            session.pending_review = pending
            return session, f"重新生成成功：\n\n{content}\n\n是否需要重新生成？"

        if kind in {"generate_chapter", "revise_chapter"}:
            novel_name = action.novel_name or session.active_novel
            if not novel_name:
                raise ValueError("当前还没有正在编写的小说，请先新建或切换小说。")
            if not self.storage.exists(novel_name):
                raise FileNotFoundError(f"小说《{novel_name}》不存在，请先新建。")

            chapter_id = action.chapter_id or self._extract_chapter_id(user_input)
            if not chapter_id:
                chapter_id = self.workflow.next_chapter_id(novel_name)

            outline = self._resolve_outline(
                action_outline=action.outline,
                outline_file=action.outline_file,
                user_input=user_input,
            )
            self.workflow.write_chapter(
                novel_name=novel_name,
                chapter_id=chapter_id,
                outline=outline,
            )
            content = self.workflow.read_chapter(novel_name, chapter_id)
            session.active_novel = novel_name

            if kind == "revise_chapter":
                session.pending_review = None
                return session, f"重新生成成功：\n\n{content}"

            session.pending_review = PendingChapterReview(
                novel_name=novel_name,
                chapter_id=chapter_id,
                outline=outline,
            )
            return session, f"小说《{novel_name}》{chapter_id}生成成功：\n\n{content}\n\n是否需要重新生成？"

        return (
            session,
            "我还没能理解这条指令。你可以直接说：新建小说、切换小说、列出小说、输入章节大纲、需要重生成、通过当前章节，或清空会话。",
        )

    def _generate_chat_response(
        self,
        user_input: str,
        session: AgentSessionState,
        fallback_message: str,
    ) -> str:
        chains = self.workflow.chains
        if chains is not None and hasattr(chains, "respond_to_user"):
            try:
                return chains.respond_to_user(
                    user_input=user_input,
                    active_novel=session.active_novel,
                    pending_review_summary=self._pending_summary(session),
                )
            except Exception:
                pass
        return fallback_message

    def _heuristic_plan(self, user_input: str, session: AgentSessionState) -> AgentPlan | None:
        text = user_input.strip()
        normalized = self._normalize_text(text)
        if not text:
            return AgentPlan(
                rationale="空输入",
                steps=["提示用户提供有效输入"],
                action={"kind": "unknown"},
            )

        quoted_novel = self._extract_novel_name(text)
        chapter_id = self._extract_chapter_id(text)
        outline_file = self._extract_outline_file(text)

        if normalized in {"当前状态", "状态", "status", "现在写到哪", "现在写到哪里"}:
            return AgentPlan(
                rationale="用户查询当前状态",
                steps=["读取当前会话状态"],
                action={"kind": "show_status"},
            )

        if normalized in {"列出小说", "小说列表", "有哪些小说", "listnovels", "所有小说"}:
            return AgentPlan(
                rationale="用户查询已有小说列表",
                steps=["列出工作区小说项目"],
                action={"kind": "list_novels"},
            )

        if normalized in {"清空会话", "重置会话", "resetsession", "清空状态"}:
            return AgentPlan(
                rationale="用户要求清空会话状态",
                steps=["重置当前小说与待确认章节"],
                action={"kind": "reset_session"},
            )

        if re.search(r"(新建|创建|建立).*(小说|作品)", text) and quoted_novel:
            return AgentPlan(
                rationale="用户明确要求新建小说",
                steps=["初始化小说项目", "切换当前小说"],
                action={"kind": "create_novel", "novel_name": quoted_novel},
            )

        if re.search(r"(切换到|切换至|切换|继续写|打开).*(小说|作品)?", text) and quoted_novel:
            create_if_missing = bool(re.search(r"(新建|创建|建立)", text))
            return AgentPlan(
                rationale="用户要求切换小说",
                steps=["检查目标小说是否存在", "必要时创建并切换"],
                action={
                    "kind": "switch_novel",
                    "novel_name": quoted_novel,
                    "create_if_missing": create_if_missing,
                },
            )

        if session.pending_review is not None and normalized in {
            "需要",
            "要",
            "重写",
            "重新生成",
            "再来一版",
            "换一版",
            "重新来",
            "需要重写",
            "需要重新生成",
        }:
            return AgentPlan(
                rationale="用户要求重生成待确认章节",
                steps=["使用原大纲重写当前章节"],
                action={"kind": "regenerate_chapter"},
            )

        if session.pending_review is not None and normalized in {
            "不需要",
            "不需要了",
            "不用",
            "不用了",
            "通过",
            "就这样",
            "可以了",
            "ok",
            "okay",
            "好的",
        }:
            return AgentPlan(
                rationale="用户确认当前章节通过",
                steps=["清除待确认状态"],
                action={"kind": "approve_chapter"},
            )

        if re.search(r"(修改|重写|重生成|重新生成).*(第[一二三四五六七八九十百零〇两\d]+章|ch\d+)", text, re.IGNORECASE):
            outline = None if outline_file else text
            return AgentPlan(
                rationale="用户明确要求修改已有章节",
                steps=["确定目标章节", "按新要求重写章节"],
                action={
                    "kind": "revise_chapter",
                    "novel_name": quoted_novel or session.active_novel,
                    "chapter_id": chapter_id,
                    "outline": outline,
                    "outline_file": outline_file,
                },
            )

        if outline_file or chapter_id or "大纲" in text or re.search(r"第[一二三四五六七八九十百零〇两\d]+章", text):
            outline = None if outline_file else text
            return AgentPlan(
                rationale="用户提供了章节写作输入",
                steps=["确定当前小说与章节", "生成章节并更新记忆"],
                action={
                    "kind": "generate_chapter",
                    "novel_name": quoted_novel or session.active_novel,
                    "chapter_id": chapter_id,
                    "outline": outline,
                    "outline_file": outline_file,
                },
            )

        return None

    def _resolve_outline(self, action_outline: str | None, outline_file: str | None, user_input: str) -> str:
        if outline_file:
            return self._read_outline_file(outline_file)
        if action_outline and action_outline.strip():
            return action_outline.strip()
        cleaned = user_input.strip()
        if cleaned:
            return cleaned
        raise ValueError("未能解析章节大纲，请直接提供大纲文本或大纲文件路径。")

    def _read_outline_file(self, raw_path: str) -> str:
        for path in self._candidate_paths(raw_path):
            if path.exists() and path.is_file():
                return path.read_text(encoding="utf-8")
        raise FileNotFoundError(f"未找到大纲文件：{raw_path}")

    def _candidate_paths(self, raw_path: str) -> list[Path]:
        normalized = raw_path.strip().strip("\"'")
        path = Path(normalized)
        candidates = [
            path,
            Path.cwd() / path,
            self.storage.workspace_root / path,
        ]
        unique: list[Path] = []
        seen: set[str] = set()
        for candidate in candidates:
            resolved = str(candidate)
            if resolved not in seen:
                seen.add(resolved)
                unique.append(candidate)
        return unique

    def _require_novel_name(self, novel_name: str | None, user_input: str) -> str:
        value = novel_name or self._extract_novel_name(user_input)
        if not value:
            raise ValueError("没有识别到小说名，请使用《小说名》的形式说明。")
        return value

    def _require_pending_review(self, session: AgentSessionState) -> PendingChapterReview:
        if session.pending_review is None:
            raise ValueError("当前没有等待确认的章节，无法执行这个操作。")
        return session.pending_review

    def _pending_summary(self, session: AgentSessionState) -> str:
        if session.pending_review is None:
            return "无"
        return f"{session.pending_review.novel_name} {session.pending_review.chapter_id}"

    @staticmethod
    def _normalize_text(text: str) -> str:
        normalized = text.strip().lower()
        normalized = re.sub(r"[，。！？、,.!?\s]+", "", normalized)
        return normalized

    @staticmethod
    def _extract_novel_name(text: str) -> str | None:
        match = re.search(r"《([^》]+)》", text)
        return match.group(1).strip() if match else None

    def _extract_outline_file(self, text: str) -> str | None:
        candidates = re.findall(r"([A-Za-z]:\\[^\s]+|\"[^\"]+\"|'[^']+'|[^\s]+(?:\.txt|\.md))", text)
        for candidate in candidates:
            for path in self._candidate_paths(candidate):
                if path.exists() and path.is_file():
                    return str(path)
        return None

    @staticmethod
    def _extract_chapter_id(text: str) -> str | None:
        explicit = re.search(r"\b(ch\d{1,4})\b", text, flags=re.IGNORECASE)
        if explicit:
            number = int(explicit.group(1)[2:])
            return f"ch{number:03d}"

        arabic = re.search(r"第\s*(\d+)\s*章", text)
        if arabic:
            return f"ch{int(arabic.group(1)):03d}"

        chinese = re.search(r"第\s*([一二三四五六七八九十百零〇两]+)\s*章", text)
        if not chinese:
            return None
        index = _chinese_numeral_to_int(chinese.group(1))
        return f"ch{index:03d}" if index > 0 else None


def _chinese_numeral_to_int(raw: str) -> int:
    raw = raw.strip()
    if raw.isdigit():
        return int(raw)

    digits = {
        "零": 0,
        "〇": 0,
        "一": 1,
        "二": 2,
        "两": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
    }
    units = {"十": 10, "百": 100, "千": 1000}
    total = 0
    section = 0
    number = 0
    for char in raw:
        if char in digits:
            number = digits[char]
        elif char in units:
            unit = units[char]
            section += (number or 1) * unit
            number = 0
        else:
            return 0
    total += section + number
    return total
