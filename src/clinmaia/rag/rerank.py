"""Optional LLM-based fact-linking reranker (DSPyFilter) for HippoRAG."""

from __future__ import annotations

import ast
import difflib
import json
import logging
import re
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

BEST_DSPY_PROMPT: dict[str, Any] = {
    "prog": {
        "lm": None,
        "traces": [],
        "train": [],
        "demos": [
            {
                "augmented": True,
                "question": "Are Imperial River (Florida) and Amaradia (Dolj) both located in the same country?",
                "fact_before_filter": (
                    '{"fact": [["imperial river", "is located in", "florida"], '
                    '["imperial river", "is a river in", "united states"], '
                    '["imperial river", "may refer to", "south america"], '
                    '["amaradia", "flows through", "ro ia de amaradia"], '
                    '["imperial river", "may refer to", "united states"]]}'
                ),
                "fact_after_filter": (
                    '{"fact":[["imperial river","is located in","florida"],'
                    '["imperial river","is a river in","united states"],'
                    '["amaradia","flows through","ro ia de amaradia"]]}'
                ),
            },
            {
                "augmented": True,
                "question": "In what geographic region is the country where Teafuone is located?",
                "fact_before_filter": (
                    '{"fact": [["teafuaniua", "is on the", "east"], '
                    '["motuloa", "lies between", "teafuaniua"], '
                    '["motuloa", "lies between", "teafuanonu"], '
                    '["teafuone", "is", "islet"], '
                    '["teafuone", "located in", "nukufetau"]]}'
                ),
                "fact_after_filter": (
                    '{"fact":[["teafuone","is","islet"],["teafuone","located in","nukufetau"]]}'
                ),
            },
        ],
        "system": (
            "Your input fields are:\n"
            "1. `question` (str): Query for retrieval\n"
            "2. `fact_before_filter` (str): Candidate facts to be filtered\n\n"
            "Your output fields are:\n"
            "1. `fact_after_filter` (Fact): Filtered facts in JSON format\n\n"
            "All interactions will be structured in the following way:\n\n"
            "[[ ## question ## ]]\n{question}\n\n"
            "[[ ## fact_before_filter ## ]]\n{fact_before_filter}\n\n"
            '[[ ## fact_after_filter ## ]]  # JSON: {"fact": [["s1", "p1", "o1"], ...]}\n\n'
            "[[ ## completed ## ]]\n\n"
            "Select up to 4 relevant facts from the provided candidate list that have a strong "
            'connection to the query. Only use facts from the candidate list. If none are relevant, return {"fact": []}.'
        ),
    }
}


def _validate_fact_payload(value: Any) -> list[list[str]]:
    if not isinstance(value, dict) or "fact" not in value:
        raise ValueError("Expected dict with 'fact' key")
    raw_facts = value["fact"]
    if not isinstance(raw_facts, list):
        raise ValueError("'fact' field must be a list")
    validated: list[list[str]] = []
    for item in raw_facts:
        if isinstance(item, (list, tuple)) and len(item) == 3:
            validated.append([str(part) for part in item])
    return validated


def _parse_json_or_literal(value: str) -> Any:
    try:
        parsed: Any = json.loads(value)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    if isinstance(parsed, str):
        try:
            return json.loads(parsed)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(parsed)
            except (ValueError, SyntaxError):
                return parsed
    return parsed


class DSPyFilter:
    """Fact-linking reranker that filters candidate triples with an LLM."""

    def __init__(self, hipporag: Any) -> None:
        dspy_file_path = hipporag.global_config.rerank_dspy_file_path
        self.one_input_template = (
            "[[ ## question ## ]]\n{question}\n\n"
            "[[ ## fact_before_filter ## ]]\n{fact_before_filter}\n\n"
            "Respond with the corresponding output fields, starting with the field "
            "`[[ ## fact_after_filter ## ]]` (must be formatted as a valid Fact JSON), "
            "and then ending with the marker for `[[ ## completed ## ]]`."
        )
        self.one_output_template = "[[ ## fact_after_filter ## ]]\n{fact_after_filter}\n\n[[ ## completed ## ]]"
        self.message_template = self.make_template(dspy_file_path)
        self.llm_infer_fn = hipporag.llm_model.infer
        self.model_name = hipporag.global_config.llm_name
        self.default_gen_kwargs: dict[str, Any] = {}

    def make_template(self, dspy_file_path: str | Path | None) -> list[dict[str, str]]:
        if dspy_file_path is not None:
            with Path(dspy_file_path).open("r", encoding="utf-8") as handle:
                dspy_saved = json.load(handle)
        else:
            dspy_saved = BEST_DSPY_PROMPT

        system_prompt = str(dspy_saved["prog"]["system"])
        message_template: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for demo in dspy_saved["prog"].get("demos", []):
            message_template.append(
                {
                    "role": "user",
                    "content": self.one_input_template.format(
                        question=demo["question"],
                        fact_before_filter=demo["fact_before_filter"],
                    ),
                }
            )
            message_template.append(
                {
                    "role": "assistant",
                    "content": self.one_output_template.format(
                        fact_after_filter=demo["fact_after_filter"],
                    ),
                }
            )
        return message_template

    def parse_filter(self, response: str) -> list[list[str]]:
        sections: list[tuple[str | None, list[str]]] = [(None, [])]
        header_re = re.compile(r"\[\[ ## (\w+) ## \]\]")
        for line in response.splitlines():
            match = header_re.match(line.strip())
            if match:
                sections.append((match.group(1), []))
            else:
                sections[-1][1].append(line)

        parsed: list[list[str]] = []
        for key, lines in sections:
            if key != "fact_after_filter":
                continue
            value = "\n".join(lines).strip()
            try:
                parsed = _validate_fact_payload(_parse_json_or_literal(value))
            except Exception as exc:
                logger.warning("Failed to parse fact_after_filter payload: %s", exc)
        return parsed

    def llm_call(self, question: str, fact_before_filter: str) -> str:
        messages = deepcopy(self.message_template)
        messages.append(
            {
                "role": "user",
                "content": self.one_input_template.format(
                    question=question,
                    fact_before_filter=fact_before_filter,
                ),
            }
        )
        self.default_gen_kwargs["max_completion_tokens"] = 512
        response = self.llm_infer_fn(messages=messages, model=self.model_name, **self.default_gen_kwargs)
        if isinstance(response, (tuple, list)) and response:
            return str(response[0])
        return str(response)

    def __call__(self, *args: Any, **kwargs: Any) -> tuple[list[int], list[Any], dict[str, Any]]:
        return self.rerank(*args, **kwargs)

    def rerank(
        self,
        query: str,
        candidate_items: Sequence[Any],
        candidate_indices: Sequence[int],
        len_after_rerank: int | None = None,
    ) -> tuple[list[int], list[Any], dict[str, Any]]:
        fact_before_filter = {"fact": [list(candidate_item) for candidate_item in candidate_items]}
        try:
            response = self.llm_call(query, json.dumps(fact_before_filter, ensure_ascii=False))
            generated_facts = self.parse_filter(response)
        except Exception as exc:
            logger.warning("DSPyFilter rerank failed: %s", exc)
            generated_facts = []

        candidate_strings = [str(item) for item in candidate_items]
        result_indices: list[int] = []
        for generated_fact in generated_facts:
            matches = difflib.get_close_matches(str(generated_fact), candidate_strings, n=1, cutoff=0.0)
            if not matches:
                continue
            matched_str = matches[0]
            try:
                idx = candidate_strings.index(matched_str)
                result_indices.append(idx)
            except ValueError:
                continue

        sorted_candidate_indices = [int(candidate_indices[i]) for i in result_indices]
        sorted_candidate_items = [candidate_items[i] for i in result_indices]
        limit = len_after_rerank if len_after_rerank is not None else len(sorted_candidate_indices)
        return sorted_candidate_indices[:limit], sorted_candidate_items[:limit], {"confidence": None}
