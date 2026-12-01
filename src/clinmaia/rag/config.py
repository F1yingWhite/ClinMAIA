"""Configuration for the ClinMAIA HippoRAG Personalized PageRank retrieval engine."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_first(*names: str, default: str = "") -> str:
    for name in names:
        value = os.environ.get(name)
        if value is not None and value.strip():
            return value.strip()
    return default


def _env_int(*names: str, default: int) -> int:
    raw = _env_first(*names)
    if not raw:
        return default
    return int(raw)


def _env_float(*names: str, default: float) -> float:
    raw = _env_first(*names)
    if not raw:
        return default
    return float(raw)


def _env_bool(*names: str, default: bool = False) -> bool:
    raw = _env_first(*names)
    if not raw:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class RagServiceConfig:
    """Environment-driven settings for the ClinMAIA HippoRAG retrieval service."""

    work_dir: Path
    save_dir: str
    embedding_model_name: str
    llm_model: str
    llm_base_url: str
    llm_api_key: str
    mode: str
    index_llm_name: str
    rerank_mode: str
    host: str
    port: int
    preload: bool
    corpus_dir: Path | None = None
    retrieval_top_k: int = 3
    qa_top_k: int = 3
    linking_top_k: int = 5
    passage_node_weight: float = 0.05
    damping: float = 0.5
    synonymy_edge_sim_threshold: float = 0.8
    max_chunk_size: int = 3000
    chunk_overlap_sentences: int = 1


def load_rag_config() -> RagServiceConfig:
    """Load HippoRAG configuration from ``CLINMAIA_RAG_*`` / ``RAG_*`` environment variables."""
    work_dir_raw = _env_first("CLINMAIA_RAG_WORK_DIR", "RAG_WORK_DIR", "CLINMAIA_RAG_DATA_ROOT", "RAG_DATABASE_ROOT")
    work_dir = Path(work_dir_raw).expanduser().resolve() if work_dir_raw else Path.cwd().resolve()
    corpus_dir_raw = _env_first("CLINMAIA_RAG_CORPUS_DIR", "RAG_CORPUS_DIR")
    corpus_dir = Path(corpus_dir_raw).expanduser() if corpus_dir_raw else None
    if corpus_dir is not None and not corpus_dir.is_absolute():
        corpus_dir = (work_dir / corpus_dir).resolve()
    return RagServiceConfig(
        work_dir=work_dir,
        save_dir=_env_first("CLINMAIA_RAG_SAVE_DIR", "RAG_SAVE_DIR", default="./rag_cache"),
        embedding_model_name=_env_first(
            "CLINMAIA_RAG_EMBEDDING_MODEL",
            "RAG_EMBEDDING_MODEL",
            default="./embedding_model/qwen3-embedding-4b",
        ),
        llm_model=_env_first("CLINMAIA_RAG_LLM_MODEL", "RAG_LLM_MODEL", default="qwen3.5-9b"),
        llm_base_url=_env_first(
            "CLINMAIA_RAG_LLM_BASE_URL",
            "RAG_LLM_BASE_URL",
            default="http://127.0.0.1:28082/v1",
        ),
        llm_api_key=_env_first("CLINMAIA_RAG_LLM_API_KEY", "RAG_LLM_API_KEY", default="EMPTY"),
        mode=_env_first("CLINMAIA_RAG_MODE", "RAG_MODE", default="text"),
        index_llm_name=_env_first("CLINMAIA_RAG_INDEX_LLM_NAME", "RAG_INDEX_LLM_NAME", default="gpt-5.4"),
        rerank_mode=_env_first("CLINMAIA_RAG_RERANK_MODE", "RAG_RERANK_MODE", default="vector").lower(),
        host=_env_first("CLINMAIA_RAG_HOST", "RAG_SERVICE_HOST", default="127.0.0.1"),
        port=_env_int("CLINMAIA_RAG_PORT", "RAG_SERVICE_PORT", default=8040),
        preload=_env_bool("CLINMAIA_RAG_PRELOAD", "RAG_SERVICE_PRELOAD", default=True),
        corpus_dir=corpus_dir,
        retrieval_top_k=_env_int("CLINMAIA_RAG_TOP_K", "RAG_RETRIEVAL_TOP_K", default=3),
        qa_top_k=_env_int("CLINMAIA_RAG_QA_TOP_K", "RAG_QA_TOP_K", default=3),
        linking_top_k=_env_int("CLINMAIA_RAG_LINKING_TOP_K", "RAG_LINKING_TOP_K", default=5),
        passage_node_weight=_env_float(
            "CLINMAIA_RAG_PASSAGE_NODE_WEIGHT",
            "RAG_PASSAGE_NODE_WEIGHT",
            default=0.05,
        ),
        damping=_env_float("CLINMAIA_RAG_DAMPING", "RAG_DAMPING", default=0.5),
        synonymy_edge_sim_threshold=_env_float(
            "CLINMAIA_RAG_SYNONYMY_SIM_THRESHOLD",
            "RAG_SYNONYMY_SIM_THRESHOLD",
            default=0.8,
        ),
    )


_DEFAULTS = load_rag_config()
DEFAULT_WORK_DIR = str(_DEFAULTS.work_dir)
DEFAULT_SAVE_DIR = _DEFAULTS.save_dir
DEFAULT_EMBEDDING_MODEL = _DEFAULTS.embedding_model_name
DEFAULT_LLM_MODEL = _DEFAULTS.llm_model
DEFAULT_LLM_BASE_URL = _DEFAULTS.llm_base_url
DEFAULT_LLM_API_KEY = _DEFAULTS.llm_api_key
DEFAULT_MODE = _DEFAULTS.mode
DEFAULT_INDEX_LLM_NAME = _DEFAULTS.index_llm_name
