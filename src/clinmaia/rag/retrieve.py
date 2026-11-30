"""Medical knowledge-graph retrieval helper and CLI entrypoint."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .config import RagServiceConfig, load_rag_config
from .core import BaseConfig, HippoRAG
from .llm import SimpleLLM

TOOL_NAME = "retrieve_medical_kg"

TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Retrieve relevant clinical reference passages from the prebuilt HippoRAG "
            "medical knowledge graph using Personalized PageRank."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": ["string", "array"],
                    "items": {"type": "string"},
                    "description": "Single query string or list of clinical query strings.",
                },
                "num_to_retrieve": {
                    "type": "integer",
                    "description": "Optional number of passages to return per query (default: 3).",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

_RAG_INSTANCE: HippoRAG | None = None


def _resolve_relative_path(raw: str, work_dir: Path) -> str:
    candidate = Path(raw).expanduser()
    if candidate.is_absolute():
        return str(candidate)
    # Keep relative embedding/save strings stable when work_dir matches cwd,
    # otherwise resolve relative to work_dir only if the target exists there.
    resolved = (work_dir / candidate).resolve()
    if resolved.exists():
        return str(resolved)
    return raw


def get_rag_instance(config: RagServiceConfig | None = None) -> HippoRAG:
    """Return a lazily initialized singleton ``HippoRAG`` retriever instance."""
    global _RAG_INSTANCE
    if _RAG_INSTANCE is not None:
        return _RAG_INSTANCE

    cfg = config or load_rag_config()
    original_cwd = Path.cwd()
    work_dir = cfg.work_dir.expanduser()
    changed_cwd = False
    if work_dir.is_dir() and work_dir.resolve() != original_cwd.resolve():
        # Preserve relative embedding-model cache directory naming when prebuilt caches
        # are organized under CLINMAIA_RAG_WORK_DIR.
        os.chdir(work_dir)
        changed_cwd = True

    try:
        llm = SimpleLLM(
            model_name=cfg.llm_model,
            api_key=cfg.llm_api_key,
            base_url=cfg.llm_base_url,
        )
        global_config = BaseConfig(
            mode=cfg.mode,
            llm_name=cfg.index_llm_name,
            llm_base_url=cfg.llm_base_url,
            llm_api_key=cfg.llm_api_key,
            embedding_model_name=cfg.embedding_model_name,
            synonymy_edge_sim_threshold=cfg.synonymy_edge_sim_threshold,
            retrieval_top_k=cfg.retrieval_top_k,
            passage_node_weight=cfg.passage_node_weight,
            linking_top_k=cfg.linking_top_k,
            damping=cfg.damping,
            qa_top_k=cfg.qa_top_k,
            save_dir=cfg.save_dir,
        )
        _RAG_INSTANCE = HippoRAG(
            global_config=global_config,
            save_dir=cfg.save_dir,
            llm=llm,
            embedding_model_name=cfg.embedding_model_name,
            mode=cfg.mode,
            rerank_mode=cfg.rerank_mode,
        )
        return _RAG_INSTANCE
    finally:
        if changed_cwd:
            os.chdir(original_cwd)


def clear_rag_instance_cache() -> None:
    """Reset the singleton ``HippoRAG`` instance (useful in tests)."""
    global _RAG_INSTANCE
    _RAG_INSTANCE = None


# Compatibility alias
_get_rag_instance = get_rag_instance


def retrieve_medical_kg(arguments: dict[str, Any]) -> list[list[str]]:
    """Retrieve relevant passages for one or more clinical queries."""
    raw_query = arguments["query"]
    if isinstance(raw_query, str):
        queries = [raw_query]
    elif isinstance(raw_query, list):
        queries = [str(item) for item in raw_query]
    else:
        raise TypeError(f"query must be str or list[str], got {type(raw_query)!r}")

    num_to_retrieve = arguments.get("num_to_retrieve")
    rag = get_rag_instance()
    if num_to_retrieve is not None:
        result = rag.retrieve(queries=queries, num_to_retrieve=int(num_to_retrieve))
    else:
        result = rag.retrieve(queries=queries)
    return [item.docs for item in result]


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ad-hoc medical knowledge-graph retrieval."""
    parser = argparse.ArgumentParser(description="Retrieve clinical passages from ClinMAIA HippoRAG.")
    parser.add_argument("queries", nargs="+", help="One or more clinical query strings.")
    parser.add_argument("--num", type=int, default=None, help="Number of passages to retrieve per query.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    arguments: dict[str, Any] = {"query": list(args.queries)}
    if args.num is not None:
        arguments["num_to_retrieve"] = args.num

    docs_per_query = retrieve_medical_kg(arguments)
    print(json.dumps(docs_per_query, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
