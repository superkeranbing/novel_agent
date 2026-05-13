from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _config_path() -> Path:
    override = os.getenv("NOVEL_AGENT_CONFIG")
    if override:
        return Path(override).expanduser().resolve()
    return _project_root() / "novel_agent.toml"


def _local_config_path() -> Path:
    return _project_root() / "novel_agent.local.toml"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merged[key] = _deep_merge(base[key], value)
        else:
            merged[key] = value
    return merged


def _load_project_config() -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for path in (_config_path(), _local_config_path()):
        if path.exists():
            merged = _deep_merge(
                merged,
                tomllib.loads(path.read_text(encoding="utf-8")),
            )
    return merged


def _lookup_config(*keys: str) -> Any:
    data: Any = _load_project_config()
    for key in keys:
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def get_workspace_root() -> Path:
    file_value = _lookup_config("workspace", "root")
    env_value = os.getenv("NOVEL_AGENT_WORKSPACE")
    raw = file_value or env_value
    if raw:
        return Path(raw).expanduser().resolve()
    return _project_root() / "workspace"


def get_default_model() -> str:
    return _lookup_config("model", "name") or os.getenv(
        "NOVEL_AGENT_MODEL",
        "deepseek-v4-flash",
    )


def get_openai_base_url() -> str | None:
    return _lookup_config("model", "base_url") or os.getenv("OPENAI_BASE_URL")


def get_api_key() -> str | None:
    return (
        _lookup_config("model", "api_key")
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )


def get_temperature() -> float:
    raw = _lookup_config("model", "temperature") or os.getenv(
        "NOVEL_AGENT_TEMPERATURE",
        "0.7",
    )
    return float(raw)


def get_model_disable_env_proxy() -> bool:
    raw = _lookup_config("model", "disable_env_proxy")
    if raw is None:
        return True
    return bool(raw)


def get_embedding_provider() -> str:
    return _lookup_config("embedding", "provider") or "huggingface"


def get_embedding_model() -> str:
    return _lookup_config("embedding", "model") or "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_dimension() -> int:
    raw = _lookup_config("embedding", "dimension") or 384
    return int(raw)


def get_embedding_base_url() -> str | None:
    return _lookup_config("embedding", "base_url")


def get_embedding_api_key() -> str | None:
    return _lookup_config("embedding", "api_key")


def get_embedding_disable_env_proxy() -> bool:
    raw = _lookup_config("embedding", "disable_env_proxy")
    if raw is None:
        return True
    return bool(raw)


def get_milvus_uri() -> str | None:
    return _lookup_config("milvus", "uri")


def get_milvus_token() -> str | None:
    return _lookup_config("milvus", "token")


def get_chunk_size() -> int:
    raw = _lookup_config("rag", "chunk_size") or 900
    return int(raw)


def get_chunk_overlap() -> int:
    raw = _lookup_config("rag", "chunk_overlap") or 150
    return int(raw)


def get_outline_history_limit() -> int:
    raw = _lookup_config("rag", "outline_history_limit") or 3
    return int(raw)


def get_outline_retrieval_k() -> int:
    raw = _lookup_config("rag", "outline_retrieval_k") or 4
    return int(raw)


def get_chapter_retrieval_k() -> int:
    raw = _lookup_config("rag", "chapter_retrieval_k") or 6
    return int(raw)
