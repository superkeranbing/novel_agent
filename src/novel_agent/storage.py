from __future__ import annotations

import json
import re
import hashlib
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from novel_agent.schemas import AgentSessionState

T = TypeVar("T", bound=BaseModel)


def slugify(name: str) -> str:
    normalized = re.sub(r"\s+", "-", name.strip())
    cleaned = re.sub(r"[^0-9A-Za-z\u4e00-\u9fa5\-_]", "", normalized)
    return cleaned or "novel"


def safe_collection_prefix(name: str) -> str:
    ascii_part = re.sub(r"[^0-9A-Za-z_]+", "_", name.strip()).strip("_").lower()
    if not ascii_part or ascii_part[0].isdigit():
        ascii_part = f"novel_{ascii_part}".strip("_")
    digest = hashlib.md5(name.encode("utf-8")).hexdigest()[:8]
    return f"{ascii_part}_{digest}" if ascii_part else f"novel_{digest}"


class NovelStorage:
    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root
        self.workspace_root.mkdir(parents=True, exist_ok=True)

    def novel_dir(self, novel_name: str) -> Path:
        return self.workspace_root / slugify(novel_name)

    def exists(self, novel_name: str) -> bool:
        return self.novel_dir(novel_name).exists()

    def list_novels(self) -> list[str]:
        novels: list[str] = []
        for path in self.workspace_root.iterdir():
            if path.is_dir() and (path / "meta.json").exists():
                novels.append(path.name)
        return sorted(novels)

    def init_novel(self, novel_name: str) -> Path:
        novel_dir = self.novel_dir(novel_name)
        memory_dir = novel_dir / "memory"
        chapters_dir = novel_dir / "chapters"
        outlines_dir = novel_dir / "outlines"
        rag_dir = novel_dir / "rag"
        for path in (novel_dir, memory_dir, chapters_dir, outlines_dir):
            path.mkdir(parents=True, exist_ok=True)
        rag_dir.mkdir(parents=True, exist_ok=True)

        worldview_path = memory_dir / "worldview.md"
        if not worldview_path.exists():
            worldview_path.write_text(self._default_worldview_template(novel_name), encoding="utf-8")

        manifest_path = memory_dir / "vector_manifest.json"
        if not manifest_path.exists():
            self._write_json(
                manifest_path,
                {
                    "characters": {},
                    "outlines": {},
                    "chapters": {},
                },
            )

        self._write_json(
            novel_dir / "meta.json",
            {"name": novel_name, "slug": novel_dir.name},
        )
        return novel_dir

    def worldview_path(self, novel_name: str) -> Path:
        return self.novel_dir(novel_name) / "memory" / "worldview.md"

    def outline_path(self, novel_name: str, chapter_id: str) -> Path:
        return self.novel_dir(novel_name) / "outlines" / f"{chapter_id}.txt"

    def chapter_path(self, novel_name: str, chapter_id: str) -> Path:
        return self.novel_dir(novel_name) / "chapters" / f"{chapter_id}.md"

    def load_worldview_markdown(self, novel_name: str) -> str:
        return self.worldview_path(novel_name).read_text(encoding="utf-8")

    def save_worldview_markdown(self, novel_name: str, content: str) -> Path:
        path = self.worldview_path(novel_name)
        path.write_text(content.strip() + "\n", encoding="utf-8")
        return path

    def save_outline(self, novel_name: str, chapter_id: str, outline: str) -> Path:
        path = self.outline_path(novel_name, chapter_id)
        path.write_text(outline, encoding="utf-8")
        return path

    def save_chapter_content(self, novel_name: str, chapter_id: str, content: str) -> Path:
        path = self.chapter_path(novel_name, chapter_id)
        path.write_text(content, encoding="utf-8")
        return path

    def load_outline(self, novel_name: str, chapter_id: str) -> str:
        return self.outline_path(novel_name, chapter_id).read_text(encoding="utf-8")

    def load_chapter_content(self, novel_name: str, chapter_id: str) -> str:
        return self.chapter_path(novel_name, chapter_id).read_text(encoding="utf-8")

    def list_existing_chapters(self, novel_name: str) -> list[Path]:
        chapters_dir = self.novel_dir(novel_name) / "chapters"
        if not chapters_dir.exists():
            return []
        return sorted(chapters_dir.glob("*.md"), key=lambda path: chapter_sort_key(path.stem))

    def list_existing_outlines(self, novel_name: str) -> list[Path]:
        outlines_dir = self.novel_dir(novel_name) / "outlines"
        if not outlines_dir.exists():
            return []
        return sorted(outlines_dir.glob("*.txt"), key=lambda path: chapter_sort_key(path.stem))

    def read_recent_chapters(self, novel_name: str, limit: int = 2) -> list[tuple[str, str]]:
        files = self.list_existing_chapters(novel_name)[-limit:]
        return [(path.stem, path.read_text(encoding="utf-8")) for path in files]

    def read_previous_outlines(
        self,
        novel_name: str,
        current_chapter_id: str,
        limit: int,
    ) -> list[tuple[str, str]]:
        current_key = chapter_sort_key(current_chapter_id)
        outlines: list[tuple[str, str]] = []
        for path in self.list_existing_outlines(novel_name):
            if path.stem == current_chapter_id:
                continue
            if chapter_sort_key(path.stem) < current_key:
                outlines.append((path.stem, path.read_text(encoding="utf-8")))
        return outlines[-limit:]

    def rag_db_path(self, novel_name: str) -> Path:
        return self.novel_dir(novel_name) / "rag" / "milvus.db"

    def load_manifest(self, novel_name: str) -> dict[str, Any]:
        path = self.novel_dir(novel_name) / "memory" / "vector_manifest.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def save_manifest(self, novel_name: str, manifest: dict[str, Any]) -> None:
        self._write_json(
            self.novel_dir(novel_name) / "memory" / "vector_manifest.json",
            manifest,
        )

    def next_chapter_id(self, novel_name: str) -> str:
        indices: list[int] = []
        for path in [*self.list_existing_outlines(novel_name), *self.list_existing_chapters(novel_name)]:
            match = re.search(r"(\d+)", path.stem)
            if match:
                indices.append(int(match.group(1)))
        next_index = (max(indices) + 1) if indices else 1
        return f"ch{next_index:03d}"

    def session_state_path(self, session_id: str = "default") -> Path:
        return self.workspace_root / f".agent_session.{session_id}.json"

    def load_session_state(self, session_id: str = "default") -> AgentSessionState:
        path = self.session_state_path(session_id)
        if not path.exists():
            return AgentSessionState()
        data = json.loads(path.read_text(encoding="utf-8"))
        return AgentSessionState.model_validate(data)

    def save_session_state(self, state: AgentSessionState, session_id: str = "default") -> None:
        self._write_json(
            self.session_state_path(session_id),
            state.model_dump(),
        )

    def _load_model(self, path: Path, model_type: type[T]) -> T:
        data = json.loads(path.read_text(encoding="utf-8"))
        return model_type.model_validate(data)

    def _write_json(self, path: Path, data: dict[str, Any]) -> None:
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _default_worldview_template(novel_name: str) -> str:
        return (
            f"# {novel_name} 世界观\n\n"
            "## 故事核心\n\n"
            "- 待补充\n\n"
            "## 时代与场景\n\n"
            "- 待补充\n\n"
            "## 势力与组织\n\n"
            "- 待补充\n\n"
            "## 规则与限制\n\n"
            "- 待补充\n\n"
            "## 悬念与伏笔\n\n"
            "- 待补充\n"
        )


def chapter_sort_key(chapter_id: str) -> tuple[int, str]:
    match = re.search(r"(\d+)", chapter_id)
    if not match:
        return (10**9, chapter_id)
    return (int(match.group(1)), chapter_id)
