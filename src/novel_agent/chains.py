from __future__ import annotations

import httpx

try:
    from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI
    _CHAIN_IMPORT_ERROR: Exception | None = None
except ModuleNotFoundError as exc:  # pragma: no cover - exercised only in minimal test envs
    PydanticOutputParser = None  # type: ignore[assignment]
    StrOutputParser = None  # type: ignore[assignment]
    ChatPromptTemplate = None  # type: ignore[assignment]
    ChatOpenAI = None  # type: ignore[assignment]
    _CHAIN_IMPORT_ERROR = exc

from novel_agent.config import (
    get_api_key,
    get_model_disable_env_proxy,
    get_openai_base_url,
    get_temperature,
)
from novel_agent.schemas import (
    AgentPlan,
    ChapterDraft,
    MemoryUpdate,
    RetrievalPlan,
)


class NovelChains:
    def __init__(self, model_name: str):
        self._dependency_error = _CHAIN_IMPORT_ERROR
        if ChatOpenAI is None or PydanticOutputParser is None or StrOutputParser is None or ChatPromptTemplate is None:
            self.llm = None
            self.agent_plan_parser = None
            self.retrieval_plan_parser = None
            self.chapter_draft_parser = None
            self.memory_update_parser = None
            self.text_parser = None
            return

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
        self.agent_plan_parser = PydanticOutputParser(pydantic_object=AgentPlan)
        self.retrieval_plan_parser = PydanticOutputParser(pydantic_object=RetrievalPlan)
        self.chapter_draft_parser = PydanticOutputParser(pydantic_object=ChapterDraft)
        self.memory_update_parser = PydanticOutputParser(pydantic_object=MemoryUpdate)
        self.text_parser = StrOutputParser()

    def _ensure_available(self) -> None:
        if self.llm is None:
            raise RuntimeError("LangChain dependencies are unavailable") from self._dependency_error

    def plan_user_request(
        self,
        user_input: str,
        active_novel: str | None,
        pending_review_summary: str,
    ) -> AgentPlan:
        self._ensure_available()
        prompt = ChatPromptTemplate(
            [
                (
                    "system",
                    (
                        "你是小说创作工作流的 Planner。"
                        "你只负责理解用户意图，并输出一个可执行计划。"
                        "支持的动作只有：create_novel、switch_novel、generate_chapter、"
                        "regenerate_chapter、approve_chapter、revise_chapter、show_status、unknown。"
                        "规则："
                        "1. 用户说“新建小说《X》”时，用 create_novel。"
                        "2. 用户说“继续写/切换到《X》”时，用 switch_novel；若同时含有新建意图，可设置 create_if_missing=true。"
                        "3. 用户输入章节大纲、章节要求或大纲文件路径时，优先生成或修改章节。"
                        "4. 如果当前有待确认章节，用户说“需要”“重写”“重新生成”时，用 regenerate_chapter。"
                        "5. 如果当前有待确认章节，用户说“不需要”“不用了”“通过”时，用 approve_chapter。"
                        "6. 用户明确提到“修改第X章”时，用 revise_chapter。"
                        "7. 若用户没有给 chapter_id，但明显是在继续写下一章，可留空，交给执行器推断。"
                        "8. 如果文本里像文件路径，就填到 outline_file。"
                        "9. 如果无法判断，就返回 unknown。"
                        "\n\n请严格输出 JSON，不要输出任何额外解释。\n{format_instructions}"
                    ),
                ),
                (
                    "human",
                    (
                        "当前正在编写的小说：{active_novel}\n"
                        "当前待确认章节：{pending_review_summary}\n\n"
                        "用户原始输入：\n{user_input}"
                    ),
                ),
            ]
        )
        chain = prompt | self.llm | self.agent_plan_parser
        return chain.invoke(
            {
                "active_novel": active_novel or "无",
                "pending_review_summary": pending_review_summary or "无",
                "user_input": user_input,
                "format_instructions": self.agent_plan_parser.get_format_instructions(),
            }
        )

    def respond_to_user(
        self,
        user_input: str,
        active_novel: str | None,
        pending_review_summary: str,
    ) -> str:
        self._ensure_available()
        prompt = ChatPromptTemplate(
            [
                (
                    "system",
                    (
                        "你是一个小说创作助手，要用自然、友好的中文和用户对话。"
                        "你的目标不是下命令，而是像真人助手一样理解用户、回答问题，并在必要时追问一个最关键的澄清点。"
                        "如果用户是在闲聊，正常回应即可。"
                        "如果用户明显想让你执行某个小说任务，但信息不够完整，就简短说明还缺什么信息。"
                        "如果用户已经在继续当前小说，就优先围绕当前项目给出帮助。"
                        "请保持回答简洁，避免输出 JSON、步骤列表或内部推理。"
                    ),
                ),
                (
                    "human",
                    (
                        "当前正在编写的小说：{active_novel}\n"
                        "当前待确认章节：{pending_review_summary}\n\n"
                        "用户消息：{user_input}"
                    ),
                ),
            ]
        )
        chain = prompt | self.llm | self.text_parser
        return chain.invoke(
            {
                "active_novel": active_novel or "无",
                "pending_review_summary": pending_review_summary or "无",
                "user_input": user_input,
            }
        )

    def plan_retrieval(
        self,
        chapter_id: str,
        outline: str,
        worldview_markdown: str,
        prior_outline_history: str,
    ) -> RetrievalPlan:
        self._ensure_available()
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
                        "章节 ID：{chapter_id}\n\n"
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
        self._ensure_available()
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
                        "章节 ID：{chapter_id}\n\n"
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
        self._ensure_available()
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
                        "4. 不要删除仍然成立的重要信息。"
                        "\n\n请严格按下面的格式要求返回 JSON，不要返回任何额外文字。\n"
                        "{format_instructions}"
                    ),
                ),
                (
                    "human",
                    (
                        "章节 ID：{chapter_id}\n\n"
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
