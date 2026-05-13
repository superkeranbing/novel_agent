from __future__ import annotations

import argparse
import json
from pathlib import Path

from novel_agent.config import get_default_model, get_workspace_root
from novel_agent.memory import LongTermMemoryManager
from novel_agent.service import NovelAgentService
from novel_agent.storage import NovelStorage


def build_init_service() -> NovelAgentService:
    storage = NovelStorage(get_workspace_root())
    memory_manager = LongTermMemoryManager(storage=storage, embeddings=None)
    return NovelAgentService(storage=storage, memory_manager=memory_manager)


def build_full_service() -> NovelAgentService:
    from novel_agent.chains import NovelChains
    from novel_agent.embeddings import build_embeddings

    storage = NovelStorage(get_workspace_root())
    embeddings = build_embeddings()
    memory_manager = LongTermMemoryManager(storage=storage, embeddings=embeddings)
    chains = NovelChains(get_default_model())
    return NovelAgentService(storage=storage, memory_manager=memory_manager, chains=chains)


def read_outline(args: argparse.Namespace) -> str:
    if args.outline:
        return args.outline
    if args.outline_file:
        return Path(args.outline_file).read_text(encoding="utf-8")
    raise ValueError("必须提供 `--outline` 或 `--outline-file`。")


def main() -> None:
    parser = argparse.ArgumentParser(description="Novel writing agent with LangChain + Milvus")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init", help="新建小说项目并初始化长期记忆")
    init_parser.add_argument("novel_name", help="小说名")

    ingest_parser = subparsers.add_parser("ingest-outline", help="存储某章原始大纲到长期记忆")
    ingest_parser.add_argument("novel_name", help="小说名")
    ingest_parser.add_argument("--chapter-id", required=True, help="章节 ID，例如 ch001")
    ingest_parser.add_argument("--outline", help="章节大纲文本")
    ingest_parser.add_argument("--outline-file", help="章节大纲文件路径")

    write_parser = subparsers.add_parser("write-chapter", help="使用 RAG 生成章节并自动更新长期记忆")
    write_parser.add_argument("novel_name", help="小说名")
    write_parser.add_argument("--chapter-id", required=True, help="章节 ID，例如 ch001")
    write_parser.add_argument("--outline", help="章节大纲文本")
    write_parser.add_argument("--outline-file", help="章节大纲文件路径")

    args = parser.parse_args()

    try:
        if args.command == "init":
            service = build_init_service()
            result = service.init_novel(args.novel_name)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return

        outline = read_outline(args)
        service = build_full_service()

        if args.command == "ingest-outline":
            result = service.ingest_outline(args.novel_name, args.chapter_id, outline)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return

        if args.command == "write-chapter":
            result = service.write_chapter(args.novel_name, args.chapter_id, outline)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
    except Exception as exc:
        print(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
