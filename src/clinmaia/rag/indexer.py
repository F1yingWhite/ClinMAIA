"""CLI and programmatic indexer for building ClinMAIA HippoRAG graph caches."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .chunking import (
    DEFAULT_MAX_CHUNK_SIZE,
    DEFAULT_OVERLAP_SENTENCES,
    chunk_corpus_file,
    semantic_chunking_with_char_limit,
)
from .config import RagServiceConfig, load_rag_config


def _load_text_docs_from_file(
    path: Path,
    *,
    chunk: bool,
    max_chunk_size: int,
    overlap_sentences: int,
) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        if chunk:
            return chunk_corpus_file(
                path,
                max_chunk_size=max_chunk_size,
                overlap_sentences=overlap_sentences,
            )
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            docs_from_list: list[str] = []
            for item in raw:
                text = str(item).strip()
                if not text:
                    continue
                if len(text) > max_chunk_size:
                    docs_from_list.extend(semantic_chunking_with_char_limit(text, max_chunk_size, overlap_sentences))
                else:
                    docs_from_list.append(text)
            return docs_from_list
        if isinstance(raw, dict):
            return chunk_corpus_file(
                path,
                max_chunk_size=max_chunk_size,
                overlap_sentences=overlap_sentences,
            )
        raise ValueError(f"Unsupported JSON corpus payload in {path}: {type(raw).__name__}")

    if suffix == ".jsonl":
        docs: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            text = str(row.get("content") or row.get("text") or row.get("passage") or "").strip() if isinstance(row, dict) else str(row).strip()
            if not text:
                continue
            if len(text) > max_chunk_size:
                docs.extend(semantic_chunking_with_char_limit(text, max_chunk_size, overlap_sentences))
            else:
                docs.append(text)
        return docs

    if suffix in {".txt", ".md"}:
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            return []
        if chunk or len(content) > max_chunk_size:
            return semantic_chunking_with_char_limit(content, max_chunk_size, overlap_sentences)
        return [content]

    raise ValueError(f"Unsupported corpus file extension: {path}")


def load_corpus_documents(
    input_path: str | Path,
    *,
    chunk: bool = False,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
    overlap_sentences: int = DEFAULT_OVERLAP_SENTENCES,
) -> list[str]:
    """Load passage documents from a file or directory for HippoRAG text indexing."""
    target = Path(input_path).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"Corpus path not found: {target}")
    if target.is_file():
        return _load_text_docs_from_file(
            target,
            chunk=chunk,
            max_chunk_size=max_chunk_size,
            overlap_sentences=overlap_sentences,
        )

    docs: list[str] = []
    supported_suffixes = {".json", ".jsonl", ".txt", ".md"}
    for file_path in sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in supported_suffixes):
        docs.extend(
            _load_text_docs_from_file(
                file_path,
                chunk=chunk,
                max_chunk_size=max_chunk_size,
                overlap_sentences=overlap_sentences,
            )
        )
    return docs


def load_corpus_triples(input_path: str | Path) -> list[tuple[str, str, str]]:
    """Load ``(subject, predicate, object)`` triples from JSON or JSONL."""
    target = Path(input_path).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"Triple corpus path not found: {target}")

    files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in {".json", ".jsonl"})
    triples: list[tuple[str, str, str]] = []
    for file_path in files:
        if file_path.suffix.lower() == ".jsonl":
            rows = [json.loads(line) for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            raw = json.loads(file_path.read_text(encoding="utf-8"))
            rows = raw if isinstance(raw, list) else raw.get("triples", []) if isinstance(raw, dict) else []
        for row in rows:
            if isinstance(row, (list, tuple)) and len(row) == 3:
                triples.append((str(row[0]), str(row[1]), str(row[2])))
            elif isinstance(row, dict) and {"subject", "predicate", "object"} <= set(row):
                triples.append((str(row["subject"]), str(row["predicate"]), str(row["object"])))
    return triples


def build_index(
    input_path: str | Path | None = None,
    *,
    config: RagServiceConfig | None = None,
    chunk: bool = False,
    max_chunk_size: int | None = None,
    overlap_sentences: int | None = None,
) -> dict[str, Any]:
    """Build or update a HippoRAG index from a corpus file or directory."""
    from .core import BaseConfig, HippoRAG
    from .llm import SimpleLLM

    cfg = config or load_rag_config()
    resolved_input = Path(input_path).expanduser() if input_path is not None else cfg.corpus_dir
    if resolved_input is None:
        raise ValueError(
            "No corpus input provided. Pass --input <path> or set CLINMAIA_RAG_CORPUS_DIR."
        )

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
        work_dir=str(cfg.work_dir.resolve()),
    )
    rag = HippoRAG(
        global_config=global_config,
        save_dir=cfg.save_dir,
        llm=llm,
        embedding_model_name=cfg.embedding_model_name,
        mode=cfg.mode,
        rerank_mode=cfg.rerank_mode,
        work_dir=cfg.work_dir,
    )

    if cfg.mode == "triple":
        triples = load_corpus_triples(resolved_input)
        if not triples:
            raise ValueError(f"No valid triples found under {resolved_input}")
        rag.index_triples(triples)
        indexed_items = len(triples)
    else:
        docs = load_corpus_documents(
            resolved_input,
            chunk=chunk,
            max_chunk_size=max_chunk_size or cfg.max_chunk_size,
            overlap_sentences=overlap_sentences if overlap_sentences is not None else cfg.chunk_overlap_sentences,
        )
        if not docs:
            raise ValueError(f"No documents found under {resolved_input}")
        rag.index_text(docs)
        indexed_items = len(docs)

    return {
        "mode": cfg.mode,
        "input": str(resolved_input.resolve()),
        "working_dir": rag.working_dir,
        "indexed_items": indexed_items,
        **rag.index_stats(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``clinmaia rag.index``."""
    cfg = load_rag_config()
    parser = argparse.ArgumentParser(
        description="Build a ClinMAIA HippoRAG Personalized PageRank index from a corpus file or directory."
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Path to a chunked JSON file, raw corpus file, or directory (defaults to CLINMAIA_RAG_CORPUS_DIR).",
    )
    parser.add_argument(
        "--mode",
        choices=["text", "triple"],
        default=cfg.mode,
        help=f"Indexing mode: 'text' passages or 'triple' KG facts (default: {cfg.mode}).",
    )
    parser.add_argument(
        "--chunk",
        action="store_true",
        help="Chunk raw input documents using the 3,000-char / 1-sentence-overlap splitter before indexing.",
    )
    parser.add_argument(
        "--max-chunk-size",
        type=int,
        default=cfg.max_chunk_size,
        help=f"Maximum characters per chunk when --chunk is enabled (default: {cfg.max_chunk_size}).",
    )
    parser.add_argument(
        "--overlap-sentences",
        type=int,
        default=cfg.chunk_overlap_sentences,
        help=f"Sentence overlap when --chunk is enabled (default: {cfg.chunk_overlap_sentences}).",
    )
    parser.add_argument("--work-dir", default=str(cfg.work_dir), help=f"Base work directory (default: {cfg.work_dir}).")
    parser.add_argument("--save-dir", default=cfg.save_dir, help=f"Cache output directory (default: {cfg.save_dir}).")
    parser.add_argument(
        "--embedding-model",
        default=cfg.embedding_model_name,
        help=f"SentenceTransformer model name or path (default: {cfg.embedding_model_name}).",
    )
    parser.add_argument("--llm-model", default=cfg.llm_model, help=f"OpenIE LLM model name (default: {cfg.llm_model}).")
    parser.add_argument(
        "--llm-base-url",
        default=cfg.llm_base_url,
        help=f"OpenAI-compatible OpenIE LLM base URL (default: {cfg.llm_base_url}).",
    )
    parser.add_argument(
        "--index-llm-name",
        default=cfg.index_llm_name,
        help=f"Index label used for cache naming (default: {cfg.index_llm_name}).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    resolved_work_dir = Path(args.work_dir).expanduser().resolve()
    raw_corpus_dir = ""
    for env_name in ("CLINMAIA_RAG_CORPUS_DIR", "RAG_CORPUS_DIR"):
        candidate_env = os.environ.get(env_name, "").strip()
        if candidate_env:
            raw_corpus_dir = candidate_env
            break
    resolved_corpus_dir: Path | None = None
    if raw_corpus_dir:
        candidate_corpus = Path(raw_corpus_dir).expanduser()
        resolved_corpus_dir = (
            candidate_corpus.resolve()
            if candidate_corpus.is_absolute()
            else (resolved_work_dir / candidate_corpus).resolve()
        )

    updated_cfg = replace(
        cfg,
        work_dir=resolved_work_dir,
        corpus_dir=resolved_corpus_dir,
        save_dir=args.save_dir,
        embedding_model_name=args.embedding_model,
        llm_model=args.llm_model,
        llm_base_url=args.llm_base_url,
        index_llm_name=args.index_llm_name,
        mode=args.mode,
    )
    summary = build_index(
        args.input,
        config=updated_cfg,
        chunk=args.chunk,
        max_chunk_size=args.max_chunk_size,
        overlap_sentences=args.overlap_sentences,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
