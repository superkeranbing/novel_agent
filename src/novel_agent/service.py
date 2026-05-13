from __future__ import annotations

from novel_agent.memory import LongTermMemoryManager
from novel_agent.storage import NovelStorage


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

        outline_store_result = self.memory_manager.store_outline(novel_name, chapter_id, outline)
        worldview_markdown = self.memory_manager.load_worldview(novel_name)
        prior_outline_history = self.memory_manager._format_previous_outlines(novel_name, chapter_id)
        retrieval_plan = self.chains.plan_retrieval(
            chapter_id=chapter_id,
            outline=outline,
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
            outline=outline,
            worldview_markdown=retrieved_context.worldview_markdown,
            prior_outline_history=retrieved_context.prior_outline_history,
            exact_character_cards=retrieved_context.exact_character_cards,
            related_outline_chunks=retrieved_context.related_outline_chunks,
            related_chapter_chunks=retrieved_context.related_chapter_chunks,
            writing_focus="\n".join(retrieved_context.retrieval_plan.writing_focus),
        )

        final_markdown = f"# {draft.title}\n\n{draft.content.strip()}\n"
        chapter_store_result = self.memory_manager.store_chapter(
            novel_name=novel_name,
            chapter_id=chapter_id,
            content=final_markdown,
        )

        memory_update = self.chains.update_memories(
            chapter_id=chapter_id,
            outline=outline,
            chapter_content=final_markdown,
            worldview_markdown=retrieved_context.worldview_markdown,
            known_character_cards=retrieved_context.exact_character_cards,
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

    def _ensure_full_stack(self) -> None:
        if self.memory_manager is None or self.chains is None:
            raise RuntimeError("未完成 LLM 与长期记忆模块初始化。")

    def _ensure_novel_exists(self, novel_name: str) -> None:
        if not self.storage.exists(novel_name):
            raise FileNotFoundError(
                f"小说项目不存在：{novel_name}。请先执行 `novel-agent init \"{novel_name}\"`。"
            )
