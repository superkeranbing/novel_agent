from __future__ import annotations

from dataclasses import dataclass
from typing import List

from pydantic import BaseModel, Field


class CharacterProfile(BaseModel):
    name: str = Field(description="人物名称")
    aliases: List[str] = Field(default_factory=list, description="人物别名、称呼或绰号")
    role: str = Field(default="", description="人物身份、立场或剧情功能")
    personality: str = Field(default="", description="性格特征")
    background: str = Field(default="", description="背景经历")
    goals: List[str] = Field(default_factory=list, description="当前目标")
    relationships: List[str] = Field(default_factory=list, description="重要关系")
    secrets: List[str] = Field(default_factory=list, description="未公开的秘密、隐情或真实动机")
    abilities: List[str] = Field(default_factory=list, description="能力、技能或特殊设定")
    latest_state: str = Field(default="", description="当前人物状态")
    arc_progress: str = Field(default="", description="人物弧线、成长或变化进度")

    def to_markdown(self) -> str:
        lines = [
            f"# {self.name}",
            "",
            f"- 身份：{self.role or '待补充'}",
            f"- 性格：{self.personality or '待补充'}",
            f"- 背景：{self.background or '待补充'}",
            f"- 当前状态：{self.latest_state or '待补充'}",
            f"- 人物弧线：{self.arc_progress or '待补充'}",
        ]
        if self.aliases:
            lines.append(f"- 别名：{'、'.join(self.aliases)}")
        if self.goals:
            lines.append(f"- 当前目标：{'；'.join(self.goals)}")
        if self.relationships:
            lines.append(f"- 重要关系：{'；'.join(self.relationships)}")
        if self.abilities:
            lines.append(f"- 能力与特征：{'；'.join(self.abilities)}")
        if self.secrets:
            lines.append(f"- 隐秘信息：{'；'.join(self.secrets)}")
        return "\n".join(lines)


class RetrievalPlan(BaseModel):
    character_names: List[str] = Field(default_factory=list, description="当前章节明确涉及的人物名称")
    chapter_queries: List[str] = Field(default_factory=list, description="用于召回已生成章节内容的检索查询")
    outline_queries: List[str] = Field(default_factory=list, description="用于召回历史章节大纲的检索查询")
    world_focus: List[str] = Field(default_factory=list, description="本章重点涉及的世界观主题")
    writing_focus: List[str] = Field(default_factory=list, description="本章写作时应重点强调的冲突、节奏或情绪")


class ChapterDraft(BaseModel):
    title: str = Field(description="章节标题")
    content: str = Field(description="章节正文")


class MemoryUpdate(BaseModel):
    worldview_markdown: str = Field(description="更新后的完整世界观 markdown 内容")
    characters: List[CharacterProfile] = Field(default_factory=list, description="新增或状态发生变化的人物设定")


class ChunkRecord(BaseModel):
    record_id: str
    content: str
    metadata: dict


@dataclass
class RetrievedContext:
    worldview_markdown: str
    prior_outline_history: str
    exact_character_cards: str
    related_outline_chunks: str
    related_chapter_chunks: str
    retrieval_plan: RetrievalPlan
