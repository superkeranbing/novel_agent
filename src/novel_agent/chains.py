from __future__ import annotations

import httpx

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from novel_agent.config import (
    get_api_key,
    get_model_disable_env_proxy,
    get_openai_base_url,
    get_temperature,
)
from novel_agent.schemas import ChapterDraft, MemoryUpdate, RetrievalPlan


class NovelChains:
    def __init__(self, model_name: str):
        kwargs = {
            "model": model_name,
            "temperature": get_temperature(),
        }
        if get_model_disable_env_proxy():
            kwargs["http_client"] = httpx.Client(trust_env=False)
            kwargs["http_async_client"] = httpx.AsyncClient(trust_env=False)
        base_url = get_openai_base_url()
        if base_url:
            kwargs["base_url"] = base_url
        api_key = get_api_key()
        if api_key:
            kwargs["api_key"] = api_key

        self.llm = ChatOpenAI(**kwargs)
        self.retrieval_plan_parser = PydanticOutputParser(pydantic_object=RetrievalPlan)
        self.chapter_draft_parser = PydanticOutputParser(pydantic_object=ChapterDraft)
        self.memory_update_parser = PydanticOutputParser(pydantic_object=MemoryUpdate)

    def plan_retrieval(
        self,
        chapter_id: str,
        outline: str,
        worldview_markdown: str,
        prior_outline_history: str,
    ) -> RetrievalPlan:
        prompt = ChatPromptTemplate(
            [
                (
                    "system",
                    (
                        "你是小说 RAG 检索规划助手。"
                        "请根据当前章节大纲、已有世界观和历史大纲，识别本章涉及的人物，"
                        "并生成适合召回历史章节内容和历史大纲的检索查询。"
                        "不要编造不存在的人名。"
                        "\n\n请严格按下面的格式要求返回 JSON，不要返回任何额外文字。\n"
                        "{format_instructions}"
                    ),
                ),
                (
                    "human",
                    (
                        "章节ID：{chapter_id}\n\n"
                        "当前章节大纲：\n{outline}\n\n"
                        "世界观设定：\n{worldview_markdown}\n\n"
                        "历史章节大纲：\n{prior_outline_history}"
                    ),
                ),
            ]
        )
        chain = prompt | self.llm | self.retrieval_plan_parser
        return chain.invoke(
            {
                "chapter_id": chapter_id,
                "outline": outline,
                "worldview_markdown": worldview_markdown,
                "prior_outline_history": prior_outline_history or "暂无历史章节大纲。",
                "format_instructions": self.retrieval_plan_parser.get_format_instructions(),
            }
        )

    def write_chapter(
        self,
        chapter_id: str,
        outline: str,
        worldview_markdown: str,
        prior_outline_history: str,
        exact_character_cards: str,
        related_outline_chunks: str,
        related_chapter_chunks: str,
        writing_focus: str,
    ) -> ChapterDraft:
        prompt = ChatPromptTemplate(
            [
                (
                    "system",
                    (
                        "你是长篇小说写作 Agent。"
                        "请根据章节大纲、世界观、人物状态、历史章节大纲和 RAG 召回结果，"
                        "写出可以直接作为小说正文使用的完整章节。"
                        "要求："
                        "1. 严格遵守设定与人物状态；"
                        "2. 优先延续前文冲突、情绪和因果；"
                        "3. 使用小说正文写法，不要写成摘要；"
                        "4. 有场景、动作、心理和对白；"
                        "5. 只输出章节标题和正文。"
                        "\n\n请严格按下面的格式要求返回 JSON，不要返回任何额外文字。\n"
                        "{format_instructions}"
                    ),
                ),
                (
                    "human",
                    (
                        "章节ID：{chapter_id}\n\n"
                        "当前章节大纲：\n{outline}\n\n"
                        "世界观 markdown：\n{worldview_markdown}\n\n"
                        "历史章节大纲：\n{prior_outline_history}\n\n"
                        "精确召回的人物设定：\n{exact_character_cards}\n\n"
                        "相关历史大纲片段：\n{related_outline_chunks}\n\n"
                        "相关历史章节片段：\n{related_chapter_chunks}\n\n"
                        "本章写作重点：\n{writing_focus}"
                    ),
                ),
            ]
        )
        chain = prompt | self.llm | self.chapter_draft_parser
        return chain.invoke(
            {
                "chapter_id": chapter_id,
                "outline": outline,
                "worldview_markdown": worldview_markdown,
                "prior_outline_history": prior_outline_history or "暂无历史章节大纲。",
                "exact_character_cards": exact_character_cards or "暂无已知人物设定。",
                "related_outline_chunks": related_outline_chunks or "暂无相关历史大纲片段。",
                "related_chapter_chunks": related_chapter_chunks or "暂无相关历史章节片段。",
                "writing_focus": writing_focus or "保持叙事连贯并推进本章核心事件。",
                "format_instructions": self.chapter_draft_parser.get_format_instructions(),
            }
        )

    def update_memories(
        self,
        chapter_id: str,
        outline: str,
        chapter_content: str,
        worldview_markdown: str,
        known_character_cards: str,
    ) -> MemoryUpdate:
        prompt = ChatPromptTemplate(
            [
                (
                    "system",
                    (
                        "你是小说长期记忆维护助手。"
                        "请根据本章大纲与生成出的正文，更新完整世界观 markdown，"
                        "并输出新增或状态有变化的人物设定。"
                        "要求："
                        "1. 世界观 markdown 要保留旧信息并吸收新信息；"
                        "2. 只更新本章确实带来变化的人物；"
                        "3. 新人物需要给出完整设定；"
                        "4. 不要删掉仍然成立的重要信息。"
                        "\n\n请严格按下面的格式要求返回 JSON，不要返回任何额外文字。\n"
                        "{format_instructions}"
                    ),
                ),
                (
                    "human",
                    (
                        "章节ID：{chapter_id}\n\n"
                        "本章大纲：\n{outline}\n\n"
                        "本章正文：\n{chapter_content}\n\n"
                        "旧世界观 markdown：\n{worldview_markdown}\n\n"
                        "已知人物设定：\n{known_character_cards}"
                    ),
                ),
            ]
        )
        chain = prompt | self.llm | self.memory_update_parser
        return chain.invoke(
            {
                "chapter_id": chapter_id,
                "outline": outline,
                "chapter_content": chapter_content,
                "worldview_markdown": worldview_markdown,
                "known_character_cards": known_character_cards or "暂无已知人物设定。",
                "format_instructions": self.memory_update_parser.get_format_instructions(),
            }
        )
