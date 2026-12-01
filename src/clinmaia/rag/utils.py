"""Core data structures, text normalization, hashing, and kNN utilities for HippoRAG."""

from __future__ import annotations

import ast
import json
import logging
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from hashlib import md5
from typing import Any

import numpy as np
from tqdm import tqdm

Triple = tuple[str, str, str]
logger = logging.getLogger(__name__)


@dataclass
class NerRawOutput:
    """Raw output from named-entity extraction for one passage chunk."""

    chunk_id: str
    response: str | None
    unique_entities: list[str]
    metadata: dict[str, Any]


@dataclass
class TripleRawOutput:
    """Raw output from open-IE triple extraction for one passage chunk."""

    chunk_id: str
    response: str | None
    triples: list[list[str]]
    metadata: dict[str, Any]


@dataclass
class QuerySolution:
    """Retrieved passages and scores for a single query."""

    question: str
    docs: list[str]
    doc_scores: np.ndarray | None = None
    answer: str | None = None
    gold_answers: list[str] | None = None
    gold_docs: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "gold_answers": self.gold_answers,
            "docs": self.docs[:5],
            "doc_scores": (
                [round(float(v), 4) for v in self.doc_scores.tolist()[:5]]
                if self.doc_scores is not None
                else None
            ),
            "gold_docs": self.gold_docs,
        }


def parse_string_to_list(text: str) -> Any:
    """Safely parse a stringified Python list using ``ast.literal_eval``."""
    try:
        parsed_value = ast.literal_eval(text)
        if isinstance(parsed_value, list):
            return parsed_value
        return text
    except (ValueError, SyntaxError):
        return text


def process_response(response: str) -> Any:
    """Parse a JSON response optionally wrapped in a markdown ``json`` fence."""
    if "```json" in response:
        json_str = response.split("```json", maxsplit=1)[1].split("```", maxsplit=1)[0].strip()
    else:
        json_str = response
    json_str = json_str.replace("：", ":").replace("，", ",")
    return json.loads(json_str)


def filter_invalid_triples(triples: Sequence[Sequence[Any]]) -> list[list[str]]:
    """Filter out malformed and duplicate triples, preserving insertion order."""
    unique_triples: set[tuple[str, str, str]] = set()
    valid_triples: list[list[str]] = []

    for triple in triples:
        if len(triple) != 3:
            continue
        valid_triple = [str(item) for item in triple]
        triple_key = (valid_triple[0], valid_triple[1], valid_triple[2])
        if triple_key not in unique_triples:
            unique_triples.add(triple_key)
            valid_triples.append(valid_triple)

    return valid_triples


def reformat_openie_results(
    corpus_openie_results: Sequence[dict[str, Any]],
) -> tuple[dict[str, NerRawOutput], dict[str, TripleRawOutput]]:
    """Convert serialized OpenIE records into keyed NER and triple dictionaries."""
    ner_output_dict = {
        str(chunk_item["idx"]): NerRawOutput(
            chunk_id=str(chunk_item["idx"]),
            response=None,
            metadata={},
            unique_entities=list(np.unique(chunk_item["extracted_entities"]).tolist()),
        )
        for chunk_item in corpus_openie_results
    }
    triple_output_dict = {
        str(chunk_item["idx"]): TripleRawOutput(
            chunk_id=str(chunk_item["idx"]),
            response=None,
            metadata={},
            triples=filter_invalid_triples(triples=chunk_item["extracted_triples"]),
        )
        for chunk_item in corpus_openie_results
    }
    return ner_output_dict, triple_output_dict


def text_processing_g(text: Any) -> Any:
    """Normalize an entity/relation string or list of strings for graph indexing."""
    if isinstance(text, list):
        return [text_processing_g(item) for item in text]
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = re.sub(r"[^a-z\u4e00-\u9fff]", " ", text)
    return " ".join(text.split())


def extract_entity_nodes(
    chunk_triples: Sequence[Sequence[Sequence[str]]],
) -> tuple[list[str], list[list[str]]]:
    """Extract unique graph entity nodes and per-chunk entity lists from triples."""
    chunk_triple_entities: list[list[str]] = []
    for triples in chunk_triples:
        triple_entities: set[str] = set()
        for triple in triples:
            if len(triple) == 3:
                triple_entities.update([triple[0], triple[2]])
            else:
                logger.warning("During graph construction, invalid triple is found: %s", triple)
        chunk_triple_entities.append(list(triple_entities))

    flat_entities = [ent for ents in chunk_triple_entities for ent in ents]
    graph_nodes = list(np.unique(flat_entities).tolist()) if flat_entities else []
    return graph_nodes, chunk_triple_entities


def flatten_facts(chunk_triples: Sequence[Sequence[Sequence[str]]]) -> list[Triple]:
    """Flatten per-chunk triples into a deduplicated list of 3-tuples."""
    graph_triples: list[Triple] = []
    for triples in chunk_triples:
        for triple in triples:
            if len(triple) == 3:
                graph_triples.append((str(triple[0]), str(triple[1]), str(triple[2])))
    return list(set(graph_triples))


def min_max_normalize(x: np.ndarray) -> np.ndarray:
    """Min-max normalize a 1-D array, returning ones when the range is zero."""
    if x.size == 0:
        return x
    min_val = np.min(x)
    max_val = np.max(x)
    range_val = max_val - min_val
    if range_val == 0:
        return np.ones_like(x)
    result: np.ndarray = (x - min_val) / range_val
    return result


def compute_mdhash_id(content: str, prefix: str = "") -> str:
    """Compute an MD5 content hash with an optional namespace prefix."""
    return prefix + md5(content.encode("utf-8")).hexdigest()


def clean_chunks(chunk: str) -> str:
    """Retain Chinese/Latin alphanumerics, basic punctuation, and whitespace."""
    pattern = r"[^\u4e00-\u9fa5a-zA-Z0-9.,、%()（）\s]"
    return re.sub(pattern, "", chunk)


def retrieve_knn(
    query_ids: Sequence[str],
    key_ids: Sequence[str],
    query_vecs: Any,
    key_vecs: Any,
    k: int = 2047,
    query_batch_size: int = 1000,
    key_batch_size: int = 10000,
) -> dict[str, tuple[list[str], list[float]]]:
    """Retrieve top-k cosine nearest neighbors for each query vector."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if len(key_vecs) == 0 or len(query_vecs) == 0:
        return {}

    query_tensor = torch.nn.functional.normalize(
        torch.as_tensor(np.asarray(query_vecs), dtype=torch.float32),
        dim=1,
    )
    key_tensor = torch.nn.functional.normalize(
        torch.as_tensor(np.asarray(key_vecs), dtype=torch.float32),
        dim=1,
    )

    results: dict[str, tuple[list[str], list[float]]] = {}

    def _get_batches(vecs: torch.Tensor, batch_size: int) -> Iterator[tuple[torch.Tensor, int]]:
        for start in range(0, len(vecs), batch_size):
            yield vecs[start : start + batch_size], start

    total_batches = (len(query_tensor) + query_batch_size - 1) // query_batch_size
    for query_batch, query_batch_start_idx in tqdm(
        _get_batches(query_tensor, query_batch_size),
        total=total_batches,
        desc="KNN for Queries",
    ):
        query_batch = query_batch.clone().detach().to(device)
        batch_topk_sim_scores: list[torch.Tensor] = []
        batch_topk_indices: list[torch.Tensor] = []
        offset_keys = 0

        for key_batch, _ in _get_batches(key_tensor, key_batch_size):
            key_batch_dev = key_batch.to(device)
            actual_key_batch_size = key_batch_dev.size(0)
            similarity = torch.mm(query_batch, key_batch_dev.T)
            topk_sim_scores, topk_indices = torch.topk(
                similarity,
                min(k, actual_key_batch_size),
                dim=1,
                largest=True,
                sorted=True,
            )
            topk_indices = topk_indices + offset_keys
            batch_topk_sim_scores.append(topk_sim_scores)
            batch_topk_indices.append(topk_indices)

            del similarity, key_batch_dev
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            offset_keys += actual_key_batch_size

        merged_scores = torch.cat(batch_topk_sim_scores, dim=1)
        merged_indices = torch.cat(batch_topk_indices, dim=1)
        final_topk_sim_scores, final_topk_indices = torch.topk(
            merged_scores,
            min(k, merged_scores.size(1)),
            dim=1,
            largest=True,
            sorted=True,
        )
        final_topk_indices = final_topk_indices.cpu()
        final_topk_sim_scores = final_topk_sim_scores.cpu()
        merged_indices_cpu = merged_indices.cpu()

        for row_idx in range(final_topk_indices.size(0)):
            query_idx = query_ids[query_batch_start_idx + row_idx]
            rel_indices = merged_indices_cpu[row_idx][final_topk_indices[row_idx]]
            top_key_ids = [key_ids[int(idx)] for idx in rel_indices.numpy()]
            results[query_idx] = (top_key_ids, [float(v) for v in final_topk_sim_scores[row_idx].numpy().tolist()])

        del query_batch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def fix_broken_generated_json(json_str: str) -> str:
    """Repair truncated JSON emitted when generation hits a token limit."""

    def _find_unclosed(text: str) -> list[str]:
        unclosed: list[str] = []
        inside_string = False
        escape_next = False
        for char in text:
            if inside_string:
                if escape_next:
                    escape_next = False
                elif char == "\\":
                    escape_next = True
                elif char == '"':
                    inside_string = False
            else:
                if char == '"':
                    inside_string = True
                elif char in "{[":
                    unclosed.append(char)
                elif char in "}]" and unclosed and (
                    (char == "}" and unclosed[-1] == "{")
                    or (char == "]" and unclosed[-1] == "[")
                ):
                    unclosed.pop()
        return unclosed

    try:
        json.loads(json_str)
        return json_str
    except json.JSONDecodeError:
        pass

    last_comma_index = json_str.rfind(",")
    if last_comma_index != -1:
        json_str = json_str[:last_comma_index]

    closing_map = {"{": "}", "[": "]"}
    for open_char in reversed(_find_unclosed(json_str)):
        json_str += closing_map[open_char]
    return json_str


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)
