"""Graph-enhanced HippoRAG Personalized PageRank retrieval package for ClinMAIA.

Exports are resolved lazily via PEP 562 ``__getattr__`` so lightweight utilities such as
``clinmaia.rag.chunking`` or ``clinmaia.rag.config`` never trigger optional or heavy
imports (e.g. ``torch``, ``igraph``, ``sentence_transformers``).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .chunking import (
        DEFAULT_MAX_CHUNK_SIZE,
        DEFAULT_OVERLAP_SENTENCES,
        chunk_corpus_file,
        semantic_chunking_with_char_limit,
        split_articles_into_chunks,
    )
    from .config import RagServiceConfig, load_rag_config
    from .core import BaseConfig, EmbeddingEncoder, HippoRAG, RAGmodule
    from .embedding_store import EmbeddingStore
    from .indexer import build_index, load_corpus_documents, load_corpus_triples
    from .llm import SimpleLLM, rag_llm_telemetry_recorder
    from .openie import OpenIE
    from .rerank import DSPyFilter
    from .retrieve import TOOL_NAME, TOOL_SCHEMA, get_rag_instance, retrieve_medical_kg
    from .utils import NerRawOutput, QuerySolution, TripleRawOutput

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_MAX_CHUNK_SIZE": ("clinmaia.rag.chunking", "DEFAULT_MAX_CHUNK_SIZE"),
    "DEFAULT_OVERLAP_SENTENCES": ("clinmaia.rag.chunking", "DEFAULT_OVERLAP_SENTENCES"),
    "chunk_corpus_file": ("clinmaia.rag.chunking", "chunk_corpus_file"),
    "semantic_chunking_with_char_limit": ("clinmaia.rag.chunking", "semantic_chunking_with_char_limit"),
    "split_articles_into_chunks": ("clinmaia.rag.chunking", "split_articles_into_chunks"),
    "RagServiceConfig": ("clinmaia.rag.config", "RagServiceConfig"),
    "load_rag_config": ("clinmaia.rag.config", "load_rag_config"),
    "BaseConfig": ("clinmaia.rag.core", "BaseConfig"),
    "EmbeddingEncoder": ("clinmaia.rag.core", "EmbeddingEncoder"),
    "HippoRAG": ("clinmaia.rag.core", "HippoRAG"),
    "RAGmodule": ("clinmaia.rag.core", "RAGmodule"),
    "EmbeddingStore": ("clinmaia.rag.embedding_store", "EmbeddingStore"),
    "build_index": ("clinmaia.rag.indexer", "build_index"),
    "load_corpus_documents": ("clinmaia.rag.indexer", "load_corpus_documents"),
    "load_corpus_triples": ("clinmaia.rag.indexer", "load_corpus_triples"),
    "SimpleLLM": ("clinmaia.rag.llm", "SimpleLLM"),
    "rag_llm_telemetry_recorder": ("clinmaia.rag.llm", "rag_llm_telemetry_recorder"),
    "OpenIE": ("clinmaia.rag.openie", "OpenIE"),
    "DSPyFilter": ("clinmaia.rag.rerank", "DSPyFilter"),
    "TOOL_NAME": ("clinmaia.rag.retrieve", "TOOL_NAME"),
    "TOOL_SCHEMA": ("clinmaia.rag.retrieve", "TOOL_SCHEMA"),
    "get_rag_instance": ("clinmaia.rag.retrieve", "get_rag_instance"),
    "retrieve_medical_kg": ("clinmaia.rag.retrieve", "retrieve_medical_kg"),
    "NerRawOutput": ("clinmaia.rag.utils", "NerRawOutput"),
    "QuerySolution": ("clinmaia.rag.utils", "QuerySolution"),
    "TripleRawOutput": ("clinmaia.rag.utils", "TripleRawOutput"),
}

__all__ = [
    "BaseConfig",
    "DEFAULT_MAX_CHUNK_SIZE",
    "DEFAULT_OVERLAP_SENTENCES",
    "DSPyFilter",
    "EmbeddingEncoder",
    "EmbeddingStore",
    "HippoRAG",
    "NerRawOutput",
    "OpenIE",
    "QuerySolution",
    "RAGmodule",
    "RagServiceConfig",
    "SimpleLLM",
    "TOOL_NAME",
    "TOOL_SCHEMA",
    "TripleRawOutput",
    "build_index",
    "chunk_corpus_file",
    "get_rag_instance",
    "load_corpus_documents",
    "load_corpus_triples",
    "load_rag_config",
    "rag_llm_telemetry_recorder",
    "retrieve_medical_kg",
    "semantic_chunking_with_char_limit",
    "split_articles_into_chunks",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value
