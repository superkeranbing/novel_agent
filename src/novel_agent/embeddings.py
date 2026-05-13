from __future__ import annotations

import httpx

from novel_agent.config import (
    get_api_key,
    get_embedding_api_key,
    get_embedding_base_url,
    get_embedding_disable_env_proxy,
    get_embedding_model,
    get_embedding_provider,
)


def build_embeddings() -> object:
    provider = get_embedding_provider().lower()

    if provider == "huggingface":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "缺少 HuggingFace embedding 依赖。请安装 `langchain-huggingface` 和 `sentence-transformers`。"
            ) from exc

        return HuggingFaceEmbeddings(
            model_name=get_embedding_model(),
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
            query_encode_kwargs={"normalize_embeddings": True},
        )

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        kwargs = {
            "model": get_embedding_model(),
        }
        if get_embedding_disable_env_proxy():
            kwargs["http_client"] = httpx.Client(trust_env=False)
        base_url = get_embedding_base_url()
        if base_url:
            kwargs["base_url"] = base_url
        api_key = get_embedding_api_key() or get_api_key()
        if api_key:
            kwargs["api_key"] = api_key
        return OpenAIEmbeddings(**kwargs)

    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        kwargs = {
            "model": get_embedding_model(),
        }
        base_url = get_embedding_base_url()
        if base_url:
            kwargs["base_url"] = base_url
        return OllamaEmbeddings(**kwargs)

    raise ValueError(f"不支持的 embedding provider：{provider}")
