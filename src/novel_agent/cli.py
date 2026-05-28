from __future__ import annotations

import argparse
import json
from pathlib import Path

from novel_agent.config import get_default_model, get_workspace_root
from novel_agent.service import NovelAgentService, PlanAndExecuteNovelAgent
from novel_agent.storage import NovelStorage


def build_init_service() -> NovelAgentService:
    from novel_agent.memory import LongTermMemoryManager

    storage = NovelStorage(get_workspace_root())
    memory_manager = LongTermMemoryManager(storage=storage, embeddings=None)
    return NovelAgentService(storage=storage, memory_manager=memory_manager)


def build_full_service() -> NovelAgentService:
    from novel_agent.chains import NovelChains
    from novel_agent.embeddings import build_embeddings
    from novel_agent.memory import LongTermMemoryManager

    storage = NovelStorage(get_workspace_root())
    embeddings = build_embeddings()
    memory_manager = LongTermMemoryManager(storage=storage, embeddings=embeddings)
    chains = NovelChains(get_default_model())
    return NovelAgentService(storage=storage, memory_manager=memory_manager, chains=chains)


def build_agent(session_id: str = "default") -> PlanAndExecuteNovelAgent:
    service = build_full_service()
    return PlanAndExecuteNovelAgent(storage=service.storage, workflow=service, session_id=session_id)


def read_outline(args: argparse.Namespace) -> str:
    if args.outline:
        return args.outline
    if args.outline_file:
        return Path(args.outline_file).read_text(encoding="utf-8")
    raise ValueError("必须提供 `--outline` 或 `--outline-file`。")


def run_chat_loop() -> None:
    agent = build_agent()
    print("进入小说 Agent 对话模式。输入 /help 查看帮助，输入 /exit 退出。")
    while True:
        try:
            message = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出对话。")
            return

        if not message:
            continue
        if message.lower() in {"/exit", "exit", "quit", "/quit"}:
            print("已退出对话。")
            return
        if message.lower() in {"/help", "help"}:
            print(
                "示例：\n"
                "- 新建一个小说《我的一生》\n"
                "- 第一章：主角初到异乡，误入禁地\n"
                "- workspace\\某小说\\outlines\\ch001.txt\n"
                "- 需要 / 不需要\n"
                "- 修改第一章内容，强化母子冲突\n"
                "- 切换到/新建小说《AI的一生》\n"
                "- 当前状态 / 小说列表 / 清空会话"
            )
            continue

        try:
            result = agent.handle_user_input(message)
            print(f"agent> {result.message}")
        except Exception as exc:
            print(f"agent> ERROR: {exc}")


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

    agent_parser = subparsers.add_parser("agent", help="使用纯文本与小说 Agent 对话")
    agent_parser.add_argument("message", help="用户输入的自然语言指令")

    subparsers.add_parser("chat", help="进入连续对话模式")

    args = parser.parse_args()

    try:
        if args.command == "init":
            service = build_init_service()
            result = service.init_novel(args.novel_name)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return

        if args.command == "agent":
            agent = build_agent()
            result = agent.handle_user_input(args.message)
            print(result.message)
            return

        if args.command == "chat":
            run_chat_loop()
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
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
