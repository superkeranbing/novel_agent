from __future__ import annotations

import os
import warnings
from collections import OrderedDict
from pathlib import Path

try:
    from langchain_core.documents import Document
    _MEMORY_IMPORT_ERROR: Exception | None = None
except ModuleNotFoundError as exc:  # pragma: no cover - exercised only in minimal test envs
    class Document:  # type: ignore[no-redef]
        def __init__(self, page_content: str, metadata: dict | None = None) -> None:
            self.page_content = page_content
            self.metadata = metadata or {}

    _MEMORY_IMPORT_ERROR = exc

from novel_agent.config import (
    get_chapter_retrieval_k,
    get_chunk_overlap,
    get_chunk_size,
    get_embedding_dimension,
    get_milvus_token,
    get_milvus_uri,
    get_outline_history_limit,
    get_outline_retrieval_k,
)
from novel_agent.schemas import CharacterProfile, RetrievedContext, RetrievalPlan
from novel_agent.storage import NovelStorage, chapter_sort_key, safe_collection_prefix, slugify


class LongTermMemoryManager:
    def __init__(self, storage: NovelStorage, embeddings: object | None):
        self.storage = storage
        self.embeddings = embeddings
        self._dependency_error = _MEMORY_IMPORT_ERROR
        try:
            from langchain_milvus import Milvus
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            from pymilvus import MilvusClient
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "缺少 Milvus/RAG 依赖。请安装 `langchain-milvus`、`langchain-text-splitters` 和 `pymilvus`。"
            ) from exc

        self._milvus_cls = Milvus
        self._milvus_client_cls = MilvusClient
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=get_chunk_size(),
            chunk_overlap=get_chunk_overlap(),
            separators=["\n\n", "\n", "。", "；", "，", "、", " ", ""],
        )

    def init_project(self, novel_name: str) -> dict[str, str]:
        self.storage.init_novel(novel_name)
        client = self._client(novel_name)
        for kind in ("characters", "outlines", "chapters"):
            collection_name = self._collection_name(novel_name, kind)
            if not client.has_collection(collection_name):
                client.create_collection(
                    collection_name=collection_name,
                    dimension=get_embedding_dimension(),
                    primary_field_name="pk",
                    id_type="string",
                    vector_field_name="vector",
                    metric_type="COSINE",
                    auto_id=False,
                    max_length=512,
                )
        return {
            "worldview_path": str(self.storage.worldview_path(novel_name)),
            "milvus_uri": self._connection_args(novel_name)["uri"],
        }

    def check_connection(self, novel_name: str) -> dict[str, object]:
        client = self._client(novel_name)
        collections = client.list_collections()
        return {
            "milvus_uri": self._connection_args(novel_name)["uri"],
            "collections": collections,
        }

    def store_outline(self, novel_name: str, chapter_id: str, outline: str) -> dict[str, object]:
        self.storage.save_outline(novel_name, chapter_id, outline)
        chunk_ids = self._replace_chunked_documents(
            novel_name=novel_name,
            bucket="outlines",
            record_key=chapter_id,
            text=outline,
            doc_type="chapter_outline",
            chapter_id=chapter_id,
        )
        return {
            "chapter_id": chapter_id,
            "chunk_count": len(chunk_ids),
            "outline_path": str(self.storage.novel_dir(novel_name) / "outlines" / f"{chapter_id}.txt"),
        }

    def store_chapter(
        self,
        novel_name: str,
        chapter_id: str,
        content: str,
    ) -> dict[str, object]:
        self.storage.save_chapter_content(novel_name, chapter_id, content)
        chunk_ids = self._replace_chunked_documents(
            novel_name=novel_name,
            bucket="chapters",
            record_key=chapter_id,
            text=content,
            doc_type="chapter_content",
            chapter_id=chapter_id,
        )
        return {
            "chapter_id": chapter_id,
            "chunk_count": len(chunk_ids),
            "chapter_path": str(self.storage.novel_dir(novel_name) / "chapters" / f"{chapter_id}.md"),
        }

    def upsert_characters(self, novel_name: str, characters: list[CharacterProfile]) -> list[str]:
        if not characters:
            return []

        store = self._vector_store(novel_name, "characters")
        manifest = self.storage.load_manifest(novel_name)
        upserted_ids: list[str] = []
        for character in characters:
            char_id = self._character_id(character.name)
            previous_ids = manifest["characters"].get(character.name, [])
            if previous_ids:
                self._silence_pymilvus_warnings(lambda: store.delete(ids=previous_ids))

            metadata = {
                "doc_type": "character_profile",
                "character_name": character.name,
                "aliases": ",".join(character.aliases),
                "chapter_sort_key": 0,
            }
            doc = Document(page_content=character.to_markdown(), metadata=metadata)
            self._silence_pymilvus_warnings(
                lambda: store.add_documents(documents=[doc], ids=[char_id])
            )
            manifest["characters"][character.name] = [char_id]
            upserted_ids.append(char_id)

        self.storage.save_manifest(novel_name, manifest)
        return upserted_ids

    def load_worldview(self, novel_name: str) -> str:
        return self.storage.load_worldview_markdown(novel_name)

    def save_worldview(self, novel_name: str, worldview_markdown: str) -> Path:
        return self.storage.save_worldview_markdown(novel_name, worldview_markdown)

    def build_retrieved_context(
        self,
        novel_name: str,
        chapter_id: str,
        outline: str,
        retrieval_plan: RetrievalPlan,
    ) -> RetrievedContext:
        worldview_markdown = self.load_worldview(novel_name)
        prior_outline_history = self._format_previous_outlines(novel_name, chapter_id)
        exact_characters = self._fetch_characters_by_name(
            novel_name,
            retrieval_plan.character_names,
        )
        related_outline_chunks = self._retrieve_similar_chunks(
            novel_name=novel_name,
            collection_kind="outlines",
            queries=[outline, *retrieval_plan.outline_queries],
            exclude_chapter_id=chapter_id,
            limit=get_outline_retrieval_k(),
        )
        related_chapter_chunks = self._retrieve_similar_chunks(
            novel_name=novel_name,
            collection_kind="chapters",
            queries=[outline, *retrieval_plan.chapter_queries, *retrieval_plan.character_names],
            exclude_chapter_id=chapter_id,
            limit=get_chapter_retrieval_k(),
        )
        return RetrievedContext(
            worldview_markdown=worldview_markdown,
            prior_outline_history=prior_outline_history,
            exact_character_cards=self._format_docs(exact_characters),
            related_outline_chunks=self._format_docs(related_outline_chunks),
            related_chapter_chunks=self._format_docs(related_chapter_chunks),
            retrieval_plan=retrieval_plan,
        )

    def _replace_chunked_documents(
        self,
        novel_name: str,
        bucket: str,
        record_key: str,
        text: str,
        doc_type: str,
        chapter_id: str,
    ) -> list[str]:
        store = self._vector_store(novel_name, bucket)
        manifest = self.storage.load_manifest(novel_name)
        previous_ids = manifest[bucket].get(record_key, [])
        if previous_ids:
            self._silence_pymilvus_warnings(lambda: store.delete(ids=previous_ids))

        chapter_key = chapter_sort_key(chapter_id)[0]
        chunks = self._splitter.create_documents(
            [text],
            metadatas=[
                {
                    "doc_type": doc_type,
                    "chapter_id": chapter_id,
                    "chapter_sort_key": chapter_key,
                    "record_key": record_key,
                }
            ],
        )
        ids = [f"{bucket}:{record_key}:{index:03d}" for index, _ in enumerate(chunks, start=1)]
        if chunks:
            self._silence_pymilvus_warnings(lambda: store.add_documents(documents=chunks, ids=ids))
        manifest[bucket][record_key] = ids
        self.storage.save_manifest(novel_name, manifest)
        return ids

    def _fetch_characters_by_name(
        self,
        novel_name: str,
        names: list[str],
    ) -> list[Document]:
        if not names:
            return []
        client = self._client(novel_name)
        records = client.get(
            collection_name=self._collection_name(novel_name, "characters"),
            ids=[self._character_id(name) for name in names],
            output_fields=["text", "doc_type", "character_name", "aliases", "chapter_sort_key"],
        )
        docs: list[Document] = []
        for record in records:
            page_content = str(record.get("text", "")).strip()
            if not page_content:
                continue
            metadata = {
                "doc_type": record.get("doc_type", "character_profile"),
                "character_name": record.get("character_name", ""),
                "aliases": record.get("aliases", ""),
                "chapter_sort_key": record.get("chapter_sort_key", 0),
            }
            docs.append(Document(page_content=page_content, metadata=metadata))
        return docs

    def _retrieve_similar_chunks(
        self,
        novel_name: str,
        collection_kind: str,
        queries: list[str],
        exclude_chapter_id: str,
        limit: int,
    ) -> list[Document]:
        store = self._vector_store(novel_name, collection_kind)
        seen: OrderedDict[str, Document] = OrderedDict()
        for query in queries:
            query = query.strip()
            if not query:
                continue
            try:
                docs = self._silence_pymilvus_warnings(
                    lambda: store.similarity_search(query=query, k=limit)
                )
            except Exception:
                docs = []
            for doc in docs:
                chapter_id = str(doc.metadata.get("chapter_id", ""))
                if chapter_id == exclude_chapter_id:
                    continue
                signature = f"{chapter_id}|{doc.page_content[:80]}"
                if signature not in seen:
                    seen[signature] = doc
        return list(seen.values())[:limit]

    def _format_previous_outlines(self, novel_name: str, chapter_id: str) -> str:
        records = self.storage.read_previous_outlines(
            novel_name,
            current_chapter_id=chapter_id,
            limit=get_outline_history_limit(),
        )
        if not records:
            return "暂无历史章节大纲。"
        return "\n\n".join(
            f"## {record_id}\n{content.strip()}" for record_id, content in records
        )

    @staticmethod
    def _format_docs(docs: list[Document]) -> str:
        if not docs:
            return "暂无可用召回内容。"
        parts: list[str] = []
        for index, doc in enumerate(docs, start=1):
            chapter_id = doc.metadata.get("chapter_id") or doc.metadata.get("character_name") or "unknown"
            doc_type = doc.metadata.get("doc_type", "unknown")
            parts.append(
                f"[{index}] 来源={doc_type} 标识={chapter_id}\n{doc.page_content.strip()}"
            )
        return "\n\n".join(parts)

    def _connection_args(self, novel_name: str) -> dict[str, str]:
        configured_uri = get_milvus_uri()
        if configured_uri:
            uri = configured_uri
        else:
            if os.name == "nt":
                raise RuntimeError(
                    "当前运行环境是 Windows，Milvus Lite 本地文件模式不支持 Windows；"
                    "请在 `novel_agent.local.toml` 中配置可访问的 Milvus 服务地址，例如 `http://localhost:19530`。"
                )
            uri = str(self.storage.rag_db_path(novel_name))
        args = {"uri": uri}
        token = get_milvus_token()
        if token:
            args["token"] = token
        return args

    def _client(self, novel_name: str) -> object:
        return self._milvus_client_cls(**self._connection_args(novel_name))

    def _vector_store(self, novel_name: str, kind: str) -> object:
        if self.embeddings is None:
            raise RuntimeError("当前长期记忆模块未配置 embedding 模型，无法执行向量检索。")

        from pymilvus import connections

        conn_args = self._connection_args(novel_name)
        client = self._milvus_client_cls(**conn_args)
        alias = client._using
        try:
            self._silence_pymilvus_warnings(lambda: connections.connect(alias=alias, **conn_args))
        except Exception:
            pass

        return self._silence_pymilvus_warnings(
            lambda: self._milvus_cls(
                embedding_function=self.embeddings,
                collection_name=self._collection_name(novel_name, kind),
                connection_args=conn_args,
                auto_id=False,
                primary_field="pk",
                text_field="text",
                vector_field="vector",
                enable_dynamic_field=True,
            )
        )

    @staticmethod
    def _silence_pymilvus_warnings(func):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*ORM-style PyMilvus API.*")
            warnings.filterwarnings("ignore", message=".*Collection.indexes.*")
            warnings.filterwarnings("ignore", message=".*Index.to_dict.*")
            return func()

    @staticmethod
    def _collection_name(novel_name: str, kind: str) -> str:
        return f"{safe_collection_prefix(novel_name)}_{kind}"

    @staticmethod
    def _character_id(name: str) -> str:
        return f"character:{slugify(name)}"
