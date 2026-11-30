"""OpenIE named-entity and triple extraction pipeline for HippoRAG indexing."""

from __future__ import annotations

import copy
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, TypedDict

from tqdm import tqdm

from .templates import NER_PROMPT_TEMPLATE, TRIPLE_PROMPT_TEMPLATE
from .utils import (
    NerRawOutput,
    TripleRawOutput,
    filter_invalid_triples,
    fix_broken_generated_json,
    get_logger,
)

logger = get_logger(__name__)


class ChunkInfo(TypedDict, total=False):
    num_tokens: int
    content: str
    chunk_order: list[tuple[Any, ...]]
    full_doc_ids: list[str]


@dataclass
class LLMInput:
    chunk_id: str
    input_message: list[dict[str, Any]]


def _extract_ner_from_response_safe(real_response: str) -> list[str]:
    pattern = r'\{[^{}]*"named_entities"\s*:\s*\[[^\]]*\][^{}]*\}'
    match = re.search(pattern, real_response, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group())
        named_entities = data.get("named_entities")
        if isinstance(named_entities, list):
            return [str(entity) for entity in named_entities if str(entity).strip()]
    except json.JSONDecodeError:
        return []
    return []


def _extract_triples_from_response_safe(real_response: str) -> list[list[Any]]:
    pattern = r'\{[^{}]*"triples"\s*:\s*\[[^\]]*\][^{}]*\}'
    match = re.search(pattern, real_response, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group())
        triples = data.get("triples")
        if isinstance(triples, list):
            return [list(item) for item in triples if isinstance(item, (list, tuple))]
    except json.JSONDecodeError:
        return []
    return []


class OpenIE:
    """Concurrent NER + triple extraction wrapper backed by an OpenAI-compatible LLM."""

    def __init__(self, llm_model: Any, max_retries: int = 3, max_workers: int = 10) -> None:
        self.llm_model = llm_model
        self.max_retries = max_retries
        self.max_workers = max_workers

    def ner(self, chunk_key: str, passage: str) -> NerRawOutput:
        ner_input_message = copy.deepcopy(NER_PROMPT_TEMPLATE)
        ner_input_message[1]["content"] = ner_input_message[1]["content"].replace("####片段####", passage)

        last_error = "unknown error"
        for attempt in range(self.max_retries):
            try:
                raw_response, metadata = self.llm_model.infer(messages=ner_input_message)
                real_response = (
                    fix_broken_generated_json(raw_response)
                    if metadata.get("finish_reason") == "length"
                    else raw_response
                )
                extracted_entities = _extract_ner_from_response_safe(real_response)
                unique_entities = list(dict.fromkeys(extracted_entities))
                return NerRawOutput(
                    chunk_id=chunk_key,
                    response=raw_response,
                    unique_entities=unique_entities,
                    metadata=metadata,
                )
            except Exception as exc:
                last_error = str(exc)
                logger.warning(
                    "NER extraction failed (chunk=%s, attempt=%d/%d): %s",
                    chunk_key,
                    attempt + 1,
                    self.max_retries,
                    exc,
                )
                if attempt < self.max_retries - 1:
                    time.sleep(2)

        return NerRawOutput(
            chunk_id=chunk_key,
            response=f"Error: {last_error}",
            unique_entities=[],
            metadata={"error": last_error},
        )

    def triple_extraction(
        self,
        chunk_key: str,
        passage: str,
        named_entities: list[str],
    ) -> TripleRawOutput:
        messages = copy.deepcopy(TRIPLE_PROMPT_TEMPLATE)
        messages[1]["content"] = (
            messages[1]["content"]
            .replace("####片段####", passage)
            .replace(
                "####实体名称json####",
                json.dumps({"named_entities": named_entities}, ensure_ascii=False),
            )
        )

        last_error = "unknown error"
        for attempt in range(self.max_retries):
            try:
                raw_response, metadata = self.llm_model.infer(messages=messages)
                real_response = (
                    fix_broken_generated_json(raw_response)
                    if metadata.get("finish_reason") == "length"
                    else raw_response
                )
                extracted_triples = _extract_triples_from_response_safe(real_response)
                triplets = filter_invalid_triples(triples=extracted_triples)
                return TripleRawOutput(
                    chunk_id=chunk_key,
                    response=raw_response,
                    metadata=metadata,
                    triples=triplets,
                )
            except Exception as exc:
                last_error = str(exc)
                logger.warning(
                    "Triple extraction failed (chunk=%s, attempt=%d/%d): %s",
                    chunk_key,
                    attempt + 1,
                    self.max_retries,
                    exc,
                )
                if attempt < self.max_retries - 1:
                    time.sleep(2)

        return TripleRawOutput(
            chunk_id=chunk_key,
            response=f"Error: {last_error}",
            metadata={"error": last_error},
            triples=[],
        )

    def _process_single_chunk(self, chunk_key: str, passage: str) -> tuple[NerRawOutput, TripleRawOutput]:
        ner_output = self.ner(chunk_key=chunk_key, passage=passage)
        triple_output = self.triple_extraction(
            chunk_key=chunk_key,
            passage=passage,
            named_entities=ner_output.unique_entities,
        )
        return ner_output, triple_output

    def batch_openie(
        self,
        chunks: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, NerRawOutput], dict[str, TripleRawOutput]]:
        """Run concurrent NER + triple extraction over a batch of passage chunks."""
        chunk_passages = {chunk_key: str(chunk["content"]) for chunk_key, chunk in chunks.items()}
        ner_results_dict: dict[str, NerRawOutput] = {}
        triple_results_dict: dict[str, TripleRawOutput] = {}

        total_prompt_tokens = 0
        total_completion_tokens = 0
        num_cache_hit = 0

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self._process_single_chunk, chunk_key, passage): chunk_key
                for chunk_key, passage in chunk_passages.items()
            }
            pbar = tqdm(as_completed(futures), total=len(futures), desc="OpenIE Pipeline (NER + Triples)")
            for future in pbar:
                chunk_key = futures[future]
                try:
                    ner_res, triple_res = future.result()
                    ner_results_dict[chunk_key] = ner_res
                    triple_results_dict[chunk_key] = triple_res
                    for res in (ner_res, triple_res):
                        if res.metadata:
                            total_prompt_tokens += int(res.metadata.get("prompt_tokens", 0) or 0)
                            total_completion_tokens += int(res.metadata.get("completion_tokens", 0) or 0)
                            if res.metadata.get("cache_hit"):
                                num_cache_hit += 1
                except Exception as exc:
                    logger.error("OpenIE worker error (chunk=%s): %s", chunk_key, exc)
                    ner_results_dict[chunk_key] = NerRawOutput(
                        chunk_id=chunk_key,
                        response="",
                        unique_entities=[],
                        metadata={},
                    )
                    triple_results_dict[chunk_key] = TripleRawOutput(
                        chunk_id=chunk_key,
                        response="",
                        metadata={},
                        triples=[],
                    )

                pbar.set_postfix(
                    {
                        "prompt_tokens": total_prompt_tokens,
                        "completion_tokens": total_completion_tokens,
                        "cache_hits": num_cache_hit,
                    }
                )

        return ner_results_dict, triple_results_dict
