"""Graph-enhanced HippoRAG Personalized PageRank (PPR) retrieval engine.

Preserves all manuscript hyperparameters:
- Passage chunking: 3,000 characters with 1-sentence overlap (``clinmaia.rag.chunking``)
- Synonymy edges: cosine similarity >= 0.8 (``synonymy_edge_sim_threshold = 0.8``)
- Fact-linking candidates: top-5 (``linking_top_k = 5``)
- Passage reset weight: ``passage_node_weight = 0.05`` (beta = 0.05)
- Personalized PageRank damping: ``damping = 0.5`` (alpha = 0.5)
- Top passages returned: ``retrieval_top_k = 3``, ``qa_top_k = 3``
"""

from __future__ import annotations

import ast
import importlib
import json
import logging
import os
import re
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from .embedding_store import EmbeddingStore
from .openie import OpenIE
from .rerank import DSPyFilter
from .utils import (
    QuerySolution,
    clean_chunks,
    compute_mdhash_id,
    extract_entity_nodes,
    flatten_facts,
    min_max_normalize,
    reformat_openie_results,
    retrieve_knn,
    text_processing_g,
)

PROMPT: dict[str, str] = {
    "RAG": (
        "下面是从知识库中召回的相关知识片段（文本或三元组），请综合这些事实，回答用户的问题。\n"
        "<RAG召回片段>\n"
        "{retrieval}\n"
        "<问题>\n"
        "{query}\n"
    )
}

logger = logging.getLogger(__name__)


def _import_igraph() -> Any:
    try:
        return importlib.import_module("igraph")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "The 'igraph' package is required for HippoRAG Personalized PageRank retrieval. "
            "Install optional dependencies with: uv sync --extra rag"
        ) from exc


def _import_sentence_transformer() -> Any:
    try:
        mod = importlib.import_module("sentence_transformers")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "The 'sentence-transformers' package is required to encode HippoRAG queries and passages. "
            "Install optional dependencies with: uv sync --extra rag"
        ) from exc
    return mod.SentenceTransformer


@dataclass
class BaseConfig:
    """Hyperparameter configuration for HippoRAG indexing and PPR retrieval."""

    mode: str = field(
        default="text",
        metadata={"help": "RAG mode: 'text' for passage retrieval, 'triple' for KG triple retrieval."},
    )
    llm_name: str = field(
        default="qwen3.5-9b",
        metadata={"help": "Index/QA LLM identifier used for cache naming and OpenIE."},
    )
    llm_base_url: str | None = field(default=None, metadata={"help": "OpenAI-compatible LLM base URL."})
    llm_api_key: str | None = field(default=None, metadata={"help": "OpenAI-compatible LLM API key."})
    embedding_model_name: str | None = field(default=None, metadata={"help": "SentenceTransformer model name or path."})
    embedding_batch_size: int = field(default=16, metadata={"help": "Batch size for embedding encoding."})
    save_openie: bool = field(default=True, metadata={"help": "Persist OpenIE intermediate JSON checkpoints."})

    synonymy_edge_topk: int = field(default=2047, metadata={"help": "kNN candidate count for synonymy edges."})
    synonymy_edge_query_batch_size: int = field(default=1000)
    synonymy_edge_key_batch_size: int = field(default=10000)
    synonymy_edge_sim_threshold: float = field(default=0.8, metadata={"help": "Cosine threshold for synonymy edges."})

    retrieval_top_k: int = field(default=3, metadata={"help": "Default number of passages returned per query."})
    passage_node_weight: float = field(default=0.05, metadata={"help": "Passage reset weight beta in PPR."})
    linking_top_k: int = field(default=5, metadata={"help": "Maximum fact-linking candidates per query."})
    damping: float = field(default=0.5, metadata={"help": "Personalized PageRank damping factor alpha."})
    rerank_dspy_file_path: str | None = field(default=None)
    qa_top_k: int = field(default=3, metadata={"help": "Top passages injected into downstream RAG QA prompts."})
    save_dir: str = field(default="./rag_cache", metadata={"help": "Root directory for HippoRAG graph/vector caches."})
    work_dir: str | None = field(default=None, metadata={"help": "Base directory for resolving relative cache/model paths."})


class EmbeddingEncoder:
    """L2-normalized SentenceTransformer encoder with lazy optional import."""

    def __init__(self, embedding_model_name: str) -> None:
        sentence_transformer_cls = _import_sentence_transformer()
        self.model = sentence_transformer_cls(embedding_model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        normalized = [text.replace("\n", " ") if text != "" else " " for text in texts]
        return np.asarray([self.model.encode(item) for item in normalized], dtype=np.float32)

    def batch_encode(self, texts: str | Sequence[str], batch_size: int = 16) -> np.ndarray:
        items = [texts] if isinstance(texts, str) else list(texts)
        if not items:
            return np.empty((0,), dtype=np.float32)
        results: Any = np.concatenate(
            [self.encode(items[i : i + batch_size]) for i in range(0, len(items), batch_size)],
            axis=0,
        )
        if hasattr(results, "detach") and hasattr(results, "cpu") and hasattr(results, "numpy"):
            results = results.detach().cpu().numpy()
        results_arr = np.asarray(results, dtype=np.float32)
        norms = np.linalg.norm(results_arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        normalized: np.ndarray = results_arr / norms
        return normalized


# Compatibility alias
LoadEmbeddingModel = EmbeddingEncoder


def _safe_parse_fact(content: str) -> list[str]:
    try:
        parsed = ast.literal_eval(content)
    except (SyntaxError, ValueError):
        parsed = json.loads(content)
    if isinstance(parsed, (list, tuple)) and len(parsed) == 3:
        return [str(part) for part in parsed]
    raise ValueError(f"Invalid serialized fact triple: {content!r}")


class HippoRAG:
    """HippoRAG graph-enhanced Personalized PageRank retriever for medical knowledge."""

    def __init__(
        self,
        global_config: BaseConfig | None = None,
        save_dir: str | None = None,
        llm: Any = None,
        embedding_model_name: str | None = None,
        mode: str | None = None,
        rerank_mode: str | None = None,
        work_dir: str | Path | None = None,
    ) -> None:
        self.global_config = global_config if global_config is not None else BaseConfig()
        if save_dir is not None:
            self.global_config.save_dir = save_dir
        if embedding_model_name is not None:
            self.global_config.embedding_model_name = embedding_model_name
        if mode is not None:
            self.global_config.mode = mode
        if work_dir is not None:
            self.global_config.work_dir = str(Path(work_dir).expanduser().resolve())

        if not self.global_config.embedding_model_name:
            raise ValueError("embedding_model_name must be provided via argument or BaseConfig")

        self.mode = self.global_config.mode
        self.llm_model = llm

        base_work_dir = (
            Path(self.global_config.work_dir).expanduser().resolve()
            if self.global_config.work_dir
            else Path.cwd().resolve()
        )
        save_dir_path = Path(self.global_config.save_dir).expanduser()
        if not save_dir_path.is_absolute():
            save_dir_path = (base_work_dir / save_dir_path).resolve()

        llm_label = self.global_config.llm_name.replace("/", "_")
        embedding_label = self.global_config.embedding_model_name.replace("/", "_").replace(".", "")
        sub_dir = f"{llm_label}{embedding_label}" if self.mode == "text" else f"kg{embedding_label}"
        self.working_dir = str((save_dir_path / sub_dir).resolve())
        os.makedirs(self.working_dir, exist_ok=True)

        resolved_embedding_model = self.global_config.embedding_model_name
        candidate_embedding = Path(resolved_embedding_model).expanduser()
        if resolved_embedding_model.startswith("~") or candidate_embedding.is_absolute():
            resolved_embedding_model = str(candidate_embedding)
        else:
            work_relative = (base_work_dir / candidate_embedding).resolve()
            if work_relative.exists():
                resolved_embedding_model = str(work_relative)
        self.embedding_model = EmbeddingEncoder(resolved_embedding_model)

        self.entity_embedding_store = EmbeddingStore(
            self.embedding_model,
            os.path.join(self.working_dir, "entity_embeddings"),
            self.global_config.embedding_batch_size,
            "entity",
        )
        self.fact_embedding_store = EmbeddingStore(
            self.embedding_model,
            os.path.join(self.working_dir, "fact_embeddings"),
            self.global_config.embedding_batch_size,
            "fact",
        )

        if self.mode == "text":
            self.chunk_embedding_store: EmbeddingStore | None = EmbeddingStore(
                self.embedding_model,
                os.path.join(self.working_dir, "chunk_embeddings"),
                self.global_config.embedding_batch_size,
                "chunk",
            )
            self.openie: OpenIE | None = OpenIE(llm_model=self.llm_model)
            self.openie_results_path = os.path.join(self.working_dir, f"openie_results_ner_{llm_label}.json")
            self.target_store = self.chunk_embedding_store
        else:
            self.chunk_embedding_store = None
            self.openie = None
            self.openie_results_path = ""
            self.target_store = self.fact_embedding_store

        self._graph_pickle_filename = os.path.join(self.working_dir, "graph.pickle")
        self.graph: Any = self.initialize_graph()
        if rerank_mode is not None:
            configured_rerank = rerank_mode
        else:
            configured_rerank = (
                os.environ.get("CLINMAIA_RAG_RERANK_MODE", "").strip()
                or os.environ.get("RAG_RERANK_MODE", "").strip()
                or "vector"
            )
        self.rerank_mode = configured_rerank.strip().lower()
        self.rerank_filter = DSPyFilter(self) if self.rerank_mode == "llm" else None
        self.ready_to_retrieve = False

        self.rerank_time = 0.0
        self.ppr_time = 0.0
        self.all_retrieval_time = 0.0
        self.node_to_node_stats: dict[tuple[str, str], float] = {}
        self.ent_node_to_target_ids: dict[str, set[str]] = {}

        self.query_to_embedding: dict[str, dict[str, np.ndarray]] = {"triple": {}, "target": {}}
        self.entity_node_keys: list[str] = []
        self.fact_node_keys: list[str] = []
        self.target_node_keys: list[str] = []
        self.node_name_to_vertex_idx: dict[str, int] = {}
        self.entity_node_idxs: list[int] = []
        self.target_node_idxs: list[int] = []
        self.entity_embeddings: np.ndarray = np.empty((0,), dtype=np.float32)
        self.fact_embeddings: np.ndarray = np.empty((0,), dtype=np.float32)
        self.target_embeddings: np.ndarray = np.empty((0,), dtype=np.float32)
        self.entity_id_to_row: dict[str, dict[str, str]] = {}

    def initialize_graph(self) -> Any:
        ig = _import_igraph()
        self._graph_pickle_filename = os.path.join(self.working_dir, "graph.pickle")
        if os.path.exists(self._graph_pickle_filename):
            preloaded_graph = ig.Graph.Read_Pickle(self._graph_pickle_filename)
            logger.info(
                "Loaded graph from %s with %d nodes",
                self._graph_pickle_filename,
                preloaded_graph.vcount(),
            )
            return preloaded_graph
        return ig.Graph(directed=False)

    def index_stats(self) -> dict[str, int]:
        """Return basic vertex, edge, and store counts for readiness reporting."""
        return {
            "node_count": int(self.graph.vcount()) if self.graph is not None else 0,
            "edge_count": int(self.graph.ecount()) if self.graph is not None else 0,
            "target_count": len(self.target_store.get_all_ids()),
            "entity_count": len(self.entity_embedding_store.get_all_ids()),
            "fact_count": len(self.fact_embedding_store.get_all_ids()),
        }

    def index_text(self, docs: Sequence[str]) -> None:
        if self.mode != "text" or self.chunk_embedding_store is None or self.openie is None:
            raise ValueError("Cannot index text in 'triple' mode.")
        logger.info("Indexing %d documents via OpenIE", len(docs))

        clean_docs = [clean_chunks(doc) for doc in docs]
        self.chunk_embedding_store.insert_strings(clean_docs)
        chunk_to_rows = self.chunk_embedding_store.get_all_id_to_rows()
        all_openie_info, chunk_keys_to_process = self.load_existing_openie(chunk_to_rows.keys())

        chunk_keys_list = list(chunk_keys_to_process)
        batch_size = 50
        for start in range(0, len(chunk_keys_list), batch_size):
            batch_keys = chunk_keys_list[start : start + batch_size]
            new_openie_rows_batch = {key: chunk_to_rows[key] for key in batch_keys}
            new_ner, new_triple = self.openie.batch_openie(new_openie_rows_batch)
            all_openie_info = self.merge_openie_results(all_openie_info, new_openie_rows_batch, new_ner, new_triple)
            if self.global_config.save_openie:
                self.save_openie_results(all_openie_info)

        _, triple_results_dict = reformat_openie_results(all_openie_info)
        chunk_ids = list(chunk_to_rows.keys())
        chunk_triples = [
            [text_processing_g(t) for t in triple_results_dict[chunk_id].triples]
            if chunk_id in triple_results_dict
            else []
            for chunk_id in chunk_ids
        ]

        entity_nodes, chunk_triple_entities = extract_entity_nodes(chunk_triples)
        facts = flatten_facts(chunk_triples)

        self.entity_embedding_store.insert_strings(entity_nodes)
        self.fact_embedding_store.insert_strings([str(fact) for fact in facts])

        self._add_text_graph_edges(chunk_ids, chunk_triples, chunk_triple_entities)
        self.augment_graph(accumulate=True)

        # Add synonymy edges idempotently onto the in-memory graph so passage-entity,
        # entity-entity, and synonymy edges are published together in one atomic save.
        self.add_synonymy_edges()
        self.augment_graph(accumulate=False)
        self.save_igraph()
        self.ready_to_retrieve = False

    def _existing_edge_pairs(self) -> tuple[set[frozenset[str]], set[str]]:
        existing_pairs: set[frozenset[str]] = set()
        targets_with_entity_edges: set[str] = set()
        if self.graph.ecount() > 0 and "name" in self.graph.vs.attribute_names():
            names = self.graph.vs["name"]
            for edge in self.graph.es:
                u_name = str(names[edge.source])
                v_name = str(names[edge.target])
                existing_pairs.add(frozenset((u_name, v_name)))
                if (u_name.startswith("chunk-") or u_name.startswith("fact-")) and v_name.startswith("entity-"):
                    targets_with_entity_edges.add(u_name)
                elif (v_name.startswith("chunk-") or v_name.startswith("fact-")) and u_name.startswith("entity-"):
                    targets_with_entity_edges.add(v_name)
        return existing_pairs, targets_with_entity_edges

    def _add_text_graph_edges(
        self,
        chunk_ids: Sequence[str],
        chunk_triples: Sequence[Sequence[Sequence[str]]],
        chunk_triple_entities: Sequence[Sequence[str]],
    ) -> None:
        current_graph_nodes = set(self.graph.vs["name"]) if "name" in self.graph.vs.attribute_names() else set()
        existing_edge_pairs, chunks_with_passage_edges = self._existing_edge_pairs()

        for chunk_key, triples in zip(chunk_ids, chunk_triples, strict=False):
            is_new_chunk = chunk_key not in current_graph_nodes
            needs_repair = not is_new_chunk and chunk_key not in chunks_with_passage_edges
            for triple in triples:
                if len(triple) != 3:
                    continue
                node_1 = compute_mdhash_id(content=triple[0], prefix="entity-")
                node_2 = compute_mdhash_id(content=triple[2], prefix="entity-")
                self.ent_node_to_target_ids[node_1] = self.ent_node_to_target_ids.get(node_1, set()) | {chunk_key}
                self.ent_node_to_target_ids[node_2] = self.ent_node_to_target_ids.get(node_2, set()) | {chunk_key}
                if is_new_chunk:
                    self.node_to_node_stats[(node_1, node_2)] = (
                        self.node_to_node_stats.get((node_1, node_2), 0.0) + 1.0
                    )
                    self.node_to_node_stats[(node_2, node_1)] = (
                        self.node_to_node_stats.get((node_2, node_1), 0.0) + 1.0
                    )
                elif needs_repair and frozenset((node_1, node_2)) not in existing_edge_pairs:
                    self.node_to_node_stats[(node_1, node_2)] = max(
                        self.node_to_node_stats.get((node_1, node_2), 0.0),
                        1.0,
                    )
                    self.node_to_node_stats[(node_2, node_1)] = max(
                        self.node_to_node_stats.get((node_2, node_1), 0.0),
                        1.0,
                    )

        for idx, chunk_key in enumerate(chunk_ids):
            is_new_chunk = chunk_key not in current_graph_nodes
            for chunk_ent in chunk_triple_entities[idx]:
                node_key = compute_mdhash_id(chunk_ent, prefix="entity-")
                self.ent_node_to_target_ids[node_key] = self.ent_node_to_target_ids.get(node_key, set()) | {chunk_key}
                if is_new_chunk or frozenset((chunk_key, node_key)) not in existing_edge_pairs:
                    self.node_to_node_stats[(chunk_key, node_key)] = 1.0

    def index_triples(self, triples: Sequence[tuple[str, str, str]]) -> None:
        if self.mode != "triple":
            raise ValueError("Cannot index raw triples in 'text' mode.")
        logger.info("Indexing %d triples directly", len(triples))

        fact_keys = [compute_mdhash_id(str(list(t)), prefix="fact-") for t in triples]
        fact_strings = [str(list(t)) for t in triples]
        entities = {entity.lower() for t in triples for entity in (t[0], t[2])}

        self.entity_embedding_store.insert_strings(list(entities))
        self.fact_embedding_store.insert_strings(fact_strings)

        self._add_triple_graph_edges(triples, fact_keys)
        self.augment_graph(accumulate=True)
        self.add_synonymy_edges()
        self.augment_graph(accumulate=False)
        self.save_igraph()
        self.ready_to_retrieve = False

    def _add_triple_graph_edges(
        self,
        triples: Sequence[tuple[str, str, str]],
        fact_keys: Sequence[str],
    ) -> None:
        current_graph_nodes = set(self.graph.vs["name"]) if "name" in self.graph.vs.attribute_names() else set()
        existing_edge_pairs, facts_with_entity_edges = self._existing_edge_pairs()
        for triple, fact_key in tqdm(zip(triples, fact_keys, strict=False), desc="Building Edges", total=len(triples)):
            ent1_key = compute_mdhash_id(triple[0].lower(), prefix="entity-")
            ent2_key = compute_mdhash_id(triple[2].lower(), prefix="entity-")
            self.ent_node_to_target_ids[ent1_key] = self.ent_node_to_target_ids.get(ent1_key, set()) | {fact_key}
            self.ent_node_to_target_ids[ent2_key] = self.ent_node_to_target_ids.get(ent2_key, set()) | {fact_key}
            is_new_fact = fact_key not in current_graph_nodes
            needs_repair = not is_new_fact and fact_key not in facts_with_entity_edges
            if is_new_fact:
                self.node_to_node_stats[(ent1_key, ent2_key)] = (
                    self.node_to_node_stats.get((ent1_key, ent2_key), 0.0) + 1.0
                )
                self.node_to_node_stats[(ent2_key, ent1_key)] = (
                    self.node_to_node_stats.get((ent2_key, ent1_key), 0.0) + 1.0
                )
            elif needs_repair and frozenset((ent1_key, ent2_key)) not in existing_edge_pairs:
                self.node_to_node_stats[(ent1_key, ent2_key)] = max(
                    self.node_to_node_stats.get((ent1_key, ent2_key), 0.0),
                    1.0,
                )
                self.node_to_node_stats[(ent2_key, ent1_key)] = max(
                    self.node_to_node_stats.get((ent2_key, ent1_key), 0.0),
                    1.0,
                )
            if is_new_fact or frozenset((fact_key, ent1_key)) not in existing_edge_pairs:
                self.node_to_node_stats[(fact_key, ent1_key)] = 1.0
            if is_new_fact or frozenset((fact_key, ent2_key)) not in existing_edge_pairs:
                self.node_to_node_stats[(fact_key, ent2_key)] = 1.0

    def prepare_retrieval_objects(self) -> None:
        logger.info("Preparing HippoRAG retrieval objects.")
        self.query_to_embedding = {"triple": {}, "target": {}}
        self.entity_node_keys = list(self.entity_embedding_store.get_all_ids())
        self.fact_node_keys = list(self.fact_embedding_store.get_all_ids())

        if self.mode == "text" and self.chunk_embedding_store is not None:
            self.target_node_keys = list(self.chunk_embedding_store.get_all_ids())
        else:
            self.target_node_keys = self.fact_node_keys

        if self.graph.vcount() == 0 and self.entity_node_keys:
            self.add_new_nodes()
            self.save_igraph()

        try:
            self.node_name_to_vertex_idx = {node["name"]: idx for idx, node in enumerate(self.graph.vs)}
            self.entity_node_idxs = [
                self.node_name_to_vertex_idx[k] for k in self.entity_node_keys if k in self.node_name_to_vertex_idx
            ]
            self.target_node_idxs = [
                self.node_name_to_vertex_idx[k] for k in self.target_node_keys if k in self.node_name_to_vertex_idx
            ]
        except Exception as exc:
            logger.error("Error creating node index mapping: %s", exc)
            self.node_name_to_vertex_idx = {}
            self.target_node_idxs = []

        self.entity_embeddings = np.asarray(self.entity_embedding_store.get_embeddings(self.entity_node_keys))
        self.fact_embeddings = np.asarray(self.fact_embedding_store.get_embeddings(self.fact_node_keys))
        if self.mode == "text" and self.chunk_embedding_store is not None:
            self.target_embeddings = np.asarray(self.chunk_embedding_store.get_embeddings(self.target_node_keys))
        else:
            self.target_embeddings = self.fact_embeddings

        if self.mode == "text" and not self.ent_node_to_target_ids:
            all_openie_info, _ = self.load_existing_openie([])
            _, triple_results_dict = reformat_openie_results(all_openie_info)
            chunk_triples = [
                [text_processing_g(t) for t in triple_results_dict[k].triples] if k in triple_results_dict else []
                for k in self.target_node_keys
            ]
            self.node_to_node_stats = {}
            self.ent_node_to_target_ids = {}
            self._add_text_graph_edges(self.target_node_keys, chunk_triples, [[] for _ in self.target_node_keys])
            self.node_to_node_stats = {}
        elif self.mode == "triple" and not self.ent_node_to_target_ids:
            self.ent_node_to_target_ids = {}
            known_entities = set(self.node_name_to_vertex_idx) | set(self.entity_node_keys)
            for fact_key in self.target_node_keys:
                fact = _safe_parse_fact(self.fact_embedding_store.get_row(fact_key)["content"])
                for raw_entity in (fact[0], fact[2]):
                    lower_key = compute_mdhash_id(raw_entity.lower(), prefix="entity-")
                    raw_key = compute_mdhash_id(raw_entity, prefix="entity-")
                    ent_key = (
                        lower_key
                        if lower_key in known_entities
                        else (raw_key if raw_key in known_entities else lower_key)
                    )
                    self.ent_node_to_target_ids.setdefault(ent_key, set()).add(fact_key)

        self.ready_to_retrieve = True

    def retrieve(
        self,
        queries: Sequence[str | QuerySolution],
        num_to_retrieve: int | None = None,
    ) -> list[QuerySolution]:
        retrieve_start_time = time.time()
        top_k = num_to_retrieve if num_to_retrieve is not None else self.global_config.retrieval_top_k
        if not self.ready_to_retrieve:
            self.prepare_retrieval_objects()

        self.get_query_embeddings(queries)
        retrieval_results: list[QuerySolution] = []

        for query in tqdm(queries, desc="Retrieving", total=len(queries)):
            query_str = query.question if isinstance(query, QuerySolution) else str(query)

            rerank_start = time.time()
            query_fact_scores = self.get_fact_score(query_str)
            top_k_fact_indices, top_k_facts, _ = self.rerank_facts(query_str, query_fact_scores)
            self.rerank_time += time.time() - rerank_start

            if not top_k_facts:
                logger.info("No facts linked; falling back to dense passage retrieval.")
                sorted_target_ids, sorted_target_scores = self.dense_target_retrieval(query_str)
            else:
                sorted_target_ids, sorted_target_scores = self.graph_search_with_fact_entities(
                    query=query_str,
                    link_top_k=self.global_config.linking_top_k,
                    query_fact_scores=query_fact_scores,
                    top_k_facts=top_k_facts,
                    top_k_fact_indices=top_k_fact_indices,
                    passage_node_weight=self.global_config.passage_node_weight,
                )

            top_k_docs = [
                self.target_store.get_row(self.target_node_keys[int(idx)])["content"]
                for idx in sorted_target_ids[:top_k]
            ]
            retrieval_results.append(
                QuerySolution(
                    question=query_str,
                    docs=top_k_docs,
                    doc_scores=sorted_target_scores[:top_k],
                )
            )

        self.all_retrieval_time += time.time() - retrieve_start_time
        return retrieval_results

    def dense_target_retrieval(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        query_embedding = self.query_to_embedding["target"].get(query)
        if query_embedding is None:
            query_embedding = self.embedding_model.batch_encode(query)
        if len(self.target_embeddings) == 0:
            return np.array([]), np.array([])

        scores = np.dot(self.target_embeddings, query_embedding.T)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        scores = min_max_normalize(scores)
        sorted_ids = np.argsort(scores)[::-1]
        return sorted_ids, scores[sorted_ids.tolist()]

    def graph_search_with_fact_entities(
        self,
        query: str,
        link_top_k: int,
        query_fact_scores: np.ndarray,
        top_k_facts: Sequence[Sequence[str]],
        top_k_fact_indices: Sequence[int],
        passage_node_weight: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        linking_score_map: dict[str, float] = {}
        phrase_scores: dict[str, list[float]] = {}
        num_vertices = len(self.graph.vs["name"])
        phrase_weights = np.zeros(num_vertices, dtype=np.float64)
        target_weights = np.zeros(num_vertices, dtype=np.float64)

        for rank, fact in enumerate(top_k_facts):
            fact_score = (
                float(query_fact_scores[top_k_fact_indices[rank]])
                if query_fact_scores.ndim > 0
                else float(query_fact_scores)
            )
            for raw_phrase in (fact[0], fact[2]):
                lower_key = compute_mdhash_id(content=raw_phrase.lower(), prefix="entity-")
                raw_key = compute_mdhash_id(content=raw_phrase, prefix="entity-")
                if lower_key in self.node_name_to_vertex_idx:
                    phrase_key = lower_key
                elif raw_key in self.node_name_to_vertex_idx:
                    phrase_key = raw_key
                else:
                    phrase_key = lower_key
                phrase_id = self.node_name_to_vertex_idx.get(phrase_key)
                if phrase_id is not None:
                    weight = fact_score
                    target_count = len(self.ent_node_to_target_ids.get(phrase_key, set()))
                    if target_count > 0:
                        weight /= target_count
                    phrase_weights[phrase_id] += weight
                phrase_scores.setdefault(phrase_key, []).append(fact_score)

        for phrase_key, scores in phrase_scores.items():
            linking_score_map[phrase_key] = float(np.mean(scores))

        if link_top_k:
            linking_score_map = dict(
                sorted(linking_score_map.items(), key=lambda item: item[1], reverse=True)[:link_top_k]
            )
            top_k_phrase_keys = set(linking_score_map)
            for phrase_key, pid in self.node_name_to_vertex_idx.items():
                if phrase_key not in top_k_phrase_keys:
                    phrase_weights[pid] = 0.0

        dpr_sorted_ids, dpr_sorted_scores = self.dense_target_retrieval(query)
        normalized_dpr_scores = min_max_normalize(dpr_sorted_scores)
        for i, dpr_id in enumerate(dpr_sorted_ids.tolist()):
            target_node_key = self.target_node_keys[int(dpr_id)]
            dpr_score = float(normalized_dpr_scores[i])
            if target_node_key in self.node_name_to_vertex_idx:
                target_node_id = self.node_name_to_vertex_idx[target_node_key]
                target_weights[target_node_id] = dpr_score * passage_node_weight
                target_text = self.target_store.get_row(target_node_key)["content"]
                linking_score_map[target_text] = dpr_score * passage_node_weight

        node_weights = phrase_weights + target_weights
        ppr_start = time.time()
        ppr_sorted_ids, ppr_sorted_scores = self.run_ppr(node_weights, damping=self.global_config.damping)
        self.ppr_time += time.time() - ppr_start
        return ppr_sorted_ids, ppr_sorted_scores

    def run_ppr(self, reset_prob: np.ndarray, damping: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
        clean_reset = np.where(np.isnan(reset_prob) | (reset_prob < 0), 0.0, reset_prob)
        pagerank_scores = self.graph.personalized_pagerank(
            vertices=range(len(self.node_name_to_vertex_idx)),
            damping=damping,
            directed=False,
            weights="weight",
            reset=clean_reset,
            implementation="prpack",
        )
        doc_scores = np.array([pagerank_scores[idx] for idx in self.target_node_idxs], dtype=np.float64)
        sorted_ids = np.argsort(doc_scores)[::-1]
        return sorted_ids, doc_scores[sorted_ids.tolist()]

    def rag_qa(self, queries: Sequence[str | QuerySolution]) -> list[str]:
        queries_clean = [
            QuerySolution(question=q, docs=[], doc_scores=None) if isinstance(q, str) else q for q in queries
        ]
        retrieved_solutions = self.retrieve(queries=queries_clean)
        all_qa_messages = []
        for solution in tqdm(retrieved_solutions, desc="LLM QA"):
            retrieved_content = "\n".join(solution.docs[: self.global_config.qa_top_k])
            content = PROMPT["RAG"].format(retrieval=retrieved_content, query=solution.question)
            all_qa_messages.append(
                [
                    {"role": "system", "content": "你是专业的医学问答助手"},
                    {"role": "user", "content": content},
                ]
            )
        all_qa_results = [
            self.llm_model.infer(qa_messages) for qa_messages in tqdm(all_qa_messages, desc="QA Inference")
        ]
        return [str(res[0]) if isinstance(res, (tuple, list)) else str(res) for res in all_qa_results]

    def get_query_embeddings(self, queries: Sequence[str | QuerySolution]) -> None:
        query_strings = [q.question if isinstance(q, QuerySolution) else str(q) for q in queries]
        needs_target = [q for q in query_strings if q not in self.query_to_embedding["target"]]
        needs_triple = [q for q in query_strings if q not in self.query_to_embedding["triple"]]

        if needs_target:
            embs = self.embedding_model.batch_encode(needs_target)
            for q, emb in zip(needs_target, embs, strict=False):
                self.query_to_embedding["target"][q] = emb
        if needs_triple:
            embs = self.embedding_model.batch_encode(needs_triple)
            for q, emb in zip(needs_triple, embs, strict=False):
                self.query_to_embedding["triple"][q] = emb

    def get_fact_score(self, query: str) -> np.ndarray:
        query_emb = self.query_to_embedding["triple"].get(query)
        if query_emb is None or len(self.fact_embeddings) == 0:
            return np.array([])
        scores = np.dot(self.fact_embeddings, query_emb.T)
        return min_max_normalize(np.asarray(scores, dtype=np.float32).reshape(-1))

    def rerank_facts(
        self,
        query: str,
        query_fact_scores: np.ndarray,
    ) -> tuple[list[int], list[list[str]], dict[str, Any]]:
        link_top_k = self.global_config.linking_top_k
        if len(query_fact_scores) == 0:
            return [], [], {}

        c_idx = (
            np.argsort(query_fact_scores)[-link_top_k:][::-1].tolist()
            if len(query_fact_scores) > link_top_k
            else np.argsort(query_fact_scores)[::-1].tolist()
        )
        real_ids = [self.fact_node_keys[int(idx)] for idx in c_idx]
        rows = self.fact_embedding_store.get_rows(real_ids)
        c_facts = [_safe_parse_fact(rows[fact_id]["content"]) for fact_id in real_ids]

        if self.rerank_mode != "llm" or self.rerank_filter is None:
            return (
                [int(i) for i in c_idx],
                c_facts,
                {
                    "reranker": "vector_similarity",
                    "scores": [float(query_fact_scores[int(idx)]) for idx in c_idx],
                },
            )

        top_idx, top_facts, _ = self.rerank_filter(query, c_facts, c_idx, len_after_rerank=link_top_k)
        return top_idx, top_facts, {}

    def add_synonymy_edges(self) -> None:
        self.entity_id_to_row = self.entity_embedding_store.get_all_id_to_rows()
        entity_node_keys = list(self.entity_id_to_row.keys())
        entity_embs = self.entity_embedding_store.get_embeddings(entity_node_keys)
        knn = retrieve_knn(
            query_ids=entity_node_keys,
            key_ids=entity_node_keys,
            query_vecs=entity_embs,
            key_vecs=entity_embs,
            k=self.global_config.synonymy_edge_topk,
            query_batch_size=self.global_config.synonymy_edge_query_batch_size,
            key_batch_size=self.global_config.synonymy_edge_key_batch_size,
        )

        for node_key in tqdm(knn.keys(), desc="Synonymy Edges"):
            entity = self.entity_id_to_row[node_key]["content"]
            if len(re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]", "", entity)) > 2:
                for nn, score in zip(knn[node_key][0], knn[node_key][1], strict=False):
                    if score < self.global_config.synonymy_edge_sim_threshold:
                        break
                    if nn != node_key and self.entity_id_to_row[nn]["content"] != "":
                        pair = (node_key, nn) if node_key < nn else (nn, node_key)
                        score_val = float(score)
                        if score_val > self.node_to_node_stats.get(pair, 0.0):
                            self.node_to_node_stats[pair] = score_val

    def augment_graph(self, *, accumulate: bool = True) -> None:
        self.add_new_nodes()
        self.add_new_edges(accumulate=accumulate)

    def add_new_nodes(self) -> None:
        existing = {v["name"]: v for v in self.graph.vs if "name" in v.attribute_names()}
        node_to_rows = self.entity_embedding_store.get_all_id_to_rows()
        node_to_rows.update(self.target_store.get_all_id_to_rows())

        new_nodes: dict[str, list[Any]] = defaultdict(list)
        for node_id, node in node_to_rows.items():
            node["name"] = node_id
            if node_id not in existing:
                for key, value in node.items():
                    new_nodes[key].append(value)
        if new_nodes:
            self.graph.add_vertices(n=len(new_nodes["name"]), attributes=dict(new_nodes))

    def add_new_edges(self, *, accumulate: bool = True) -> None:
        existing_edges: dict[tuple[str, str], int] = {}
        if self.graph.ecount() > 0:
            for edge in self.graph.es:
                u = self.graph.vs[edge.source]["name"]
                v = self.graph.vs[edge.target]["name"]
                existing_edges[(u, v)] = int(edge.index)
                existing_edges[(v, u)] = int(edge.index)

        valid_edges: list[tuple[str, str]] = []
        valid_weights: dict[str, list[float]] = {"weight": []}
        current_node_ids = set(self.graph.vs["name"]) if "name" in self.graph.vs.attribute_names() else set()
        seen_pairs: set[frozenset[str]] = set()
        for (u, v), weight in self.node_to_node_stats.items():
            if u in current_node_ids and v in current_node_ids and u != v:
                pair = frozenset((u, v))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                if (u, v) in existing_edges:
                    e_idx = existing_edges[(u, v)]
                    if e_idx != -1:
                        if accumulate:
                            self.graph.es[e_idx]["weight"] += weight
                        else:
                            self.graph.es[e_idx]["weight"] = max(float(self.graph.es[e_idx]["weight"]), float(weight))
                else:
                    valid_edges.append((u, v))
                    valid_weights["weight"].append(weight)
                    existing_edges[(u, v)] = -1
                    existing_edges[(v, u)] = -1

        if valid_edges:
            self.graph.add_edges(valid_edges, attributes=valid_weights)
        self.node_to_node_stats = {}

    def save_igraph(self) -> None:
        target = Path(self._graph_pickle_filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp")
        try:
            self.graph.write_pickle(str(tmp_path))
            os.replace(tmp_path, target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def load_existing_openie(self, chunk_keys: Any) -> tuple[list[dict[str, Any]], set[str]]:
        if self.openie_results_path and os.path.isfile(self.openie_results_path):
            with Path(self.openie_results_path).open("r", encoding="utf-8") as handle:
                all_openie_info = json.load(handle).get("docs", [])
            for info in all_openie_info:
                info["idx"] = compute_mdhash_id(info["passage"], "chunk-")
            exist_keys = {info["idx"] for info in all_openie_info}
            return all_openie_info, set(chunk_keys) - exist_keys
        return [], set(chunk_keys)

    def merge_openie_results(
        self,
        all_info: list[dict[str, Any]],
        chunks_to_save: dict[str, dict[str, Any]],
        ner_dict: dict[str, Any],
        triple_dict: dict[str, Any],
    ) -> list[dict[str, Any]]:
        for key, row in chunks_to_save.items():
            all_info.append(
                {
                    "idx": key,
                    "passage": row["content"],
                    "extracted_entities": ner_dict[key].unique_entities,
                    "extracted_triples": triple_dict[key].triples,
                }
            )
        return all_info

    def save_openie_results(self, all_info: list[dict[str, Any]]) -> None:
        with Path(self.openie_results_path).open("w", encoding="utf-8") as handle:
            json.dump({"docs": all_info, "avg_ent_chars": 0, "avg_ent_words": 0}, handle, ensure_ascii=False)


# Compatibility alias
RAGmodule = HippoRAG
