"""Manuscript-aligned clinical corpus chunker (3,000-char limit, 1-sentence overlap)."""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MAX_CHUNK_SIZE = 3000
DEFAULT_OVERLAP_SENTENCES = 1
DEFAULT_MAX_FILTERED_CHUNK_SIZE = 20000

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*|(?<=\.)\s+|\n+")


def _split_sentences(text: str, *, spacy_model: str | None = None) -> list[str]:
    """Split text into sentences using optional spaCy or deterministic punctuation rules."""
    if spacy_model:
        try:
            spacy_mod = importlib.import_module("spacy")
            nlp = spacy_mod.load(spacy_model)
            doc = nlp(text)
            return [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        except Exception as exc:
            logger.warning("Falling back to regex sentence splitting (spaCy unavailable: %s)", exc)

    parts = _SENTENCE_SPLIT_RE.split(text.strip())
    return [part.strip() for part in parts if part and part.strip()]


def _split_overlong_sentence(sentence: str, max_char_limit: int) -> list[str]:
    """Split a single sentence exceeding ``max_char_limit`` into bounded pieces."""
    text = sentence.strip()
    if len(text) <= max_char_limit:
        return [text] if text else []

    pieces: list[str] = []
    remaining = text
    while len(remaining) > max_char_limit:
        window = remaining[:max_char_limit]
        split_at = -1
        for sep in ("；", ";", "，", ",", " "):
            idx = window.rfind(sep)
            if idx > 0:
                split_at = idx + 1 if sep != " " else idx
                break
        if split_at <= 0:
            split_at = max_char_limit
        head = remaining[:split_at].strip()
        if head:
            pieces.append(head)
        remaining = remaining[split_at:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def _joined_length(sentences: Sequence[str]) -> int:
    if not sentences:
        return 0
    return sum(len(s) for s in sentences) + (len(sentences) - 1)


def semantic_chunking_with_char_limit(
    text: str,
    max_char_limit: int = DEFAULT_MAX_CHUNK_SIZE,
    overlap_sentences: int = DEFAULT_OVERLAP_SENTENCES,
    *,
    spacy_model: str | None = None,
) -> list[str]:
    """Chunk text into passages strictly satisfying ``len(chunk) <= max_char_limit``."""
    if not text or not text.strip():
        return []
    if max_char_limit < 1:
        raise ValueError("max_char_limit must be >= 1")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be >= 0")

    raw_sentences = _split_sentences(text, spacy_model=spacy_model)
    sentences: list[str] = []
    for raw_sentence in raw_sentences:
        if len(raw_sentence) > max_char_limit:
            sentences.extend(_split_overlong_sentence(raw_sentence, max_char_limit))
        else:
            sentences.append(raw_sentence)

    chunks: list[str] = []
    current_chunk_sentences: list[str] = []

    for sentence_text in sentences:
        if not current_chunk_sentences:
            current_chunk_sentences = [sentence_text]
            continue

        if _joined_length([*current_chunk_sentences, sentence_text]) <= max_char_limit:
            current_chunk_sentences.append(sentence_text)
            continue

        chunks.append(" ".join(current_chunk_sentences))
        overlap: list[str] = []
        if overlap_sentences > 0:
            candidate_overlap = current_chunk_sentences[-overlap_sentences:]
            # Keep only the longest trailing overlap that fits with sentence_text inside max_char_limit.
            while candidate_overlap and _joined_length([*candidate_overlap, sentence_text]) > max_char_limit:
                candidate_overlap = candidate_overlap[1:]
            overlap = candidate_overlap
        current_chunk_sentences = [*overlap, sentence_text]

    if current_chunk_sentences:
        chunks.append(" ".join(current_chunk_sentences))

    return chunks


# Legacy function name alias
semantic_chunking_with_word_limit = semantic_chunking_with_char_limit


def clean_the_chunk(chunk: str) -> str:
    """Strip trailing reference sections from medical textbook articles."""
    cleaned = re.sub(r"主要参考文献[\s\S]*", "", chunk)
    cleaned = re.sub(r"参 考 文 献[\s\S]*", "", cleaned)
    cleaned = re.sub(r"参考文献\n[\s\S]*", "", cleaned)
    return cleaned


def _perform_split(text: str, pattern: str) -> list[str]:
    if not text or not text.strip():
        return []
    chunks: list[str] = []
    parts = re.split(pattern, text)
    if parts[0] and parts[0].strip():
        chunks.append(parts[0].strip())
    for idx in range(1, len(parts), 2):
        delimiter = parts[idx]
        content = parts[idx + 1] if (idx + 1) < len(parts) else ""
        if delimiter:
            recombined = (delimiter + content).strip()
            if recombined:
                chunks.append(recombined)
    return chunks if chunks else ([text.strip()] if text.strip() else [])


def split_articles_into_chunks(
    file_path: str | Path,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
) -> list[str]:
    """Split a structured JSON corpus of books/articles into section-aware chunks."""
    primary_pattern = r"(一 、|二 、|三 、|四 、|五 、|六 、|七 、|八 、|九 、)"
    secondary_pattern = r"([一二三四五六七八九十]、)"
    tertiary_pattern = r"\n{4,}"

    all_chunks: list[str] = []
    with Path(file_path).open("r", encoding="utf-8") as handle:
        books: Any = json.load(handle)

    if isinstance(books, list):
        articles_iter: list[str] = [str(item) for item in books]
    elif isinstance(books, dict):
        articles_iter = []
        for value in books.values():
            if isinstance(value, dict):
                articles_iter.extend(str(item) for item in value.values())
            elif isinstance(value, list):
                articles_iter.extend(str(item) for item in value)
            else:
                articles_iter.append(str(value))
    else:
        raise ValueError(f"Unsupported corpus JSON structure: {type(books).__name__}")

    for article in articles_iter:
        clean_article = clean_the_chunk(article)
        initial_chunks = _perform_split(clean_article, primary_pattern)
        for chunk in initial_chunks:
            if len(chunk) > max_chunk_size:
                smaller_chunks = _perform_split(chunk, secondary_pattern)
                for mini_chunk in smaller_chunks:
                    if len(mini_chunk) > max_chunk_size:
                        all_chunks.extend(_perform_split(mini_chunk, tertiary_pattern))
                    else:
                        all_chunks.append(mini_chunk)
            else:
                all_chunks.append(chunk)

    return all_chunks


def _collect_raw_chunks(
    input_path: str | Path,
    *,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
) -> list[str]:
    target = Path(input_path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"Corpus path not found: {target}")
    if target.is_file():
        suffix = target.suffix.lower()
        if suffix == ".json":
            return split_articles_into_chunks(target, max_chunk_size=max_chunk_size)
        if suffix == ".jsonl":
            chunks: list[str] = []
            for line in target.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                text = (
                    str(row.get("content") or row.get("text") or row.get("passage") or "").strip()
                    if isinstance(row, dict)
                    else str(row).strip()
                )
                if text:
                    chunks.append(clean_the_chunk(text))
            return chunks
        if suffix in {".txt", ".md"}:
            content = clean_the_chunk(target.read_text(encoding="utf-8")).strip()
            return [content] if content else []
        raise ValueError(f"Unsupported corpus file extension: {target}")

    supported_suffixes = {".json", ".jsonl", ".txt", ".md"}
    all_raw: list[str] = []
    for file_path in sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in supported_suffixes):
        all_raw.extend(_collect_raw_chunks(file_path, max_chunk_size=max_chunk_size))
    return all_raw


def chunk_corpus_file(
    input_path: str | Path,
    *,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
    overlap_sentences: int = DEFAULT_OVERLAP_SENTENCES,
    max_raw_chunk_size: int | None = None,
    spacy_model: str | None = None,
) -> list[str]:
    """Load a corpus file or directory and produce final manuscript-spec chunks.

    By default ``max_raw_chunk_size`` is ``None`` so oversized sections are split
    via :func:`semantic_chunking_with_char_limit` rather than silently dropped.
    """
    initial_chunks = _collect_raw_chunks(input_path, max_chunk_size=max_chunk_size)
    if max_raw_chunk_size is not None:
        filtered_chunks = [chunk for chunk in initial_chunks if len(chunk) <= max_raw_chunk_size]
        dropped_count = len(initial_chunks) - len(filtered_chunks)
        if dropped_count > 0:
            logger.warning(
                "Dropped %d raw section(s) exceeding max_raw_chunk_size=%d from %s",
                dropped_count,
                max_raw_chunk_size,
                input_path,
            )
    else:
        filtered_chunks = initial_chunks
    final_chunks: list[str] = []
    for chunk in filtered_chunks:
        if len(chunk) > max_chunk_size:
            final_chunks.extend(
                semantic_chunking_with_char_limit(
                    chunk,
                    max_char_limit=max_chunk_size,
                    overlap_sentences=overlap_sentences,
                    spacy_model=spacy_model,
                )
            )
        else:
            final_chunks.append(chunk)
    return final_chunks


def save_chunks_to_json(chunks: Sequence[str], filename: str | Path) -> None:
    """Write chunked passages to a UTF-8 JSON file."""
    output_path = Path(filename)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(list(chunks), handle, ensure_ascii=False, indent=4)


def analyze_chunks(chunks: Sequence[str]) -> dict[str, Any]:
    """Compute basic length statistics for a chunked corpus."""
    if not chunks:
        return {"count": 0, "max_chars": 0, "min_chars": 0, "mean_chars": 0.0}
    lengths = [len(chunk) for chunk in chunks]
    return {
        "count": len(chunks),
        "max_chars": max(lengths),
        "min_chars": min(lengths),
        "mean_chars": round(sum(lengths) / len(lengths), 2),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to chunk a raw medical reference corpus file or directory."""
    from .config import load_rag_config

    cfg = load_rag_config()
    parser = argparse.ArgumentParser(
        description="Chunk a clinical knowledge JSON corpus (default: 3,000 chars, 1-sentence overlap)."
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Path to the input corpus JSON file or directory (defaults to CLINMAIA_RAG_CORPUS_DIR).",
    )
    parser.add_argument("--output", required=True, help="Path to the output chunked JSON file.")
    parser.add_argument(
        "--max-chunk-size",
        type=int,
        default=DEFAULT_MAX_CHUNK_SIZE,
        help=f"Maximum characters per chunk (default: {DEFAULT_MAX_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--overlap-sentences",
        type=int,
        default=DEFAULT_OVERLAP_SENTENCES,
        help=f"Sentence overlap between consecutive chunks (default: {DEFAULT_OVERLAP_SENTENCES}).",
    )
    parser.add_argument(
        "--max-raw-chunk-size",
        type=int,
        default=None,
        help="Optional upper bound to drop raw sections before sentence chunking (default: split all sections).",
    )
    parser.add_argument(
        "--spacy-model",
        default=None,
        help="Optional spaCy model name (e.g. zh_core_web_sm) for sentence segmentation.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    resolved_input = args.input or (str(cfg.corpus_dir) if cfg.corpus_dir is not None else None)
    if not resolved_input:
        parser.error("No input path provided. Pass --input <path> or set CLINMAIA_RAG_CORPUS_DIR.")

    chunks = chunk_corpus_file(
        resolved_input,
        max_chunk_size=args.max_chunk_size,
        overlap_sentences=args.overlap_sentences,
        max_raw_chunk_size=args.max_raw_chunk_size,
        spacy_model=args.spacy_model,
    )
    save_chunks_to_json(chunks, args.output)
    stats = analyze_chunks(chunks)
    print(json.dumps({"output": args.output, **stats}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
