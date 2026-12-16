"""Parquet-backed L2-normalized embedding store for HippoRAG."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .utils import compute_mdhash_id

logger = logging.getLogger(__name__)


class EmbeddingStore:
    """Persistent parquet vector store indexed by MD5 content hash IDs."""

    def __init__(
        self,
        embedding_model: Any,
        db_filename: str | Path,
        batch_size: int,
        namespace: str,
    ) -> None:
        self.embedding_model = embedding_model
        self.batch_size = batch_size
        self.namespace = namespace

        db_dir = Path(db_filename)
        if not db_dir.exists():
            logger.info("Creating embedding store directory: %s", db_dir)
            db_dir.mkdir(parents=True, exist_ok=True)

        self.filename = str(db_dir / f"vdb_{self.namespace}.parquet")
        self.hash_ids: list[str] = []
        self.texts: list[str] = []
        self.embeddings: list[Any] = []
        self.hash_id_to_idx: dict[str, int] = {}
        self.hash_id_to_row: dict[str, dict[str, str]] = {}
        self.hash_id_to_text: dict[str, str] = {}
        self.text_to_hash_id: dict[str, str] = {}
        self._load_data()

    def get_missing_string_hash_ids(self, texts: Sequence[str]) -> dict[str, dict[str, str]]:
        nodes_dict = {
            compute_mdhash_id(text, prefix=f"{self.namespace}-"): {"content": text}
            for text in texts
        }
        if not nodes_dict:
            return {}
        existing = self.hash_id_to_row.keys()
        missing_ids = [hash_id for hash_id in nodes_dict if hash_id not in existing]
        return {
            hash_id: {"hash_id": hash_id, "content": nodes_dict[hash_id]["content"]}
            for hash_id in missing_ids
        }

    def insert_strings(self, texts: Sequence[str]) -> dict[str, Any] | None:
        nodes_dict = {
            compute_mdhash_id(text, prefix=f"{self.namespace}-"): {"content": text}
            for text in texts
        }
        all_hash_ids = list(nodes_dict.keys())
        if not all_hash_ids:
            return None

        existing = self.hash_id_to_row.keys()
        missing_ids = [hash_id for hash_id in all_hash_ids if hash_id not in existing]
        logger.info(
            "Inserting %d new records (%d already exist).",
            len(missing_ids),
            len(all_hash_ids) - len(missing_ids),
        )
        if not missing_ids:
            return {}

        texts_to_encode = [nodes_dict[hash_id]["content"] for hash_id in missing_ids]
        missing_embeddings = self.embedding_model.batch_encode(texts_to_encode, batch_size=self.batch_size)
        self._upsert(missing_ids, texts_to_encode, missing_embeddings)
        return None

    def _load_data(self) -> None:
        if os.path.exists(self.filename):
            df = pd.read_parquet(self.filename)
            self.hash_ids = df["hash_id"].values.tolist()
            self.texts = df["content"].values.tolist()
            self.embeddings = df["embedding"].values.tolist()
            self._rebuild_indices()
            if not (len(self.hash_ids) == len(self.texts) == len(self.embeddings)):
                raise ValueError(f"Corrupted embedding store {self.filename}: column length mismatch")
            logger.info("Loaded %d records from %s", len(self.hash_ids), self.filename)
        else:
            self.hash_ids = []
            self.texts = []
            self.embeddings = []
            self.hash_id_to_idx = {}
            self.hash_id_to_row = {}
            self.hash_id_to_text = {}
            self.text_to_hash_id = {}

    def _rebuild_indices(self) -> None:
        self.hash_id_to_idx = {h: idx for idx, h in enumerate(self.hash_ids)}
        self.hash_id_to_row = {
            h: {"hash_id": h, "content": t} for h, t in zip(self.hash_ids, self.texts, strict=False)
        }
        self.hash_id_to_text = {h: self.texts[idx] for idx, h in enumerate(self.hash_ids)}
        self.text_to_hash_id = {self.texts[idx]: h for idx, h in enumerate(self.hash_ids)}

    def _save_data(self) -> None:
        data_to_save = pd.DataFrame(
            {
                "hash_id": self.hash_ids,
                "content": self.texts,
                "embedding": self.embeddings,
            }
        )
        data_to_save.to_parquet(self.filename, index=False)
        self._rebuild_indices()
        logger.info("Saved %d records to %s", len(self.hash_ids), self.filename)

    def _upsert(self, hash_ids: Sequence[str], texts: Sequence[str], embeddings: Any) -> None:
        self.embeddings.extend(list(embeddings))
        self.hash_ids.extend(hash_ids)
        self.texts.extend(texts)
        self._save_data()

    def delete(self, hash_ids: Sequence[str]) -> None:
        indices = sorted((self.hash_id_to_idx[h] for h in hash_ids), reverse=True)
        for idx in indices:
            self.hash_ids.pop(idx)
            self.texts.pop(idx)
            self.embeddings.pop(idx)
        self._save_data()

    def get_row(self, hash_id: str) -> dict[str, str]:
        return self.hash_id_to_row[hash_id]

    def get_hash_id(self, text: str) -> str:
        return self.text_to_hash_id[text]

    def get_rows(self, hash_ids: Sequence[str], dtype: Any = np.float32) -> dict[str, dict[str, str]]:
        del dtype
        if not hash_ids:
            return {}
        return {hash_id: self.hash_id_to_row[hash_id] for hash_id in hash_ids}

    def get_all_ids(self) -> list[str]:
        return deepcopy(self.hash_ids)

    def get_all_id_to_rows(self) -> dict[str, dict[str, str]]:
        return deepcopy(self.hash_id_to_row)

    def get_all_texts(self) -> set[str]:
        return {row["content"] for row in self.hash_id_to_row.values()}

    def get_embedding(self, hash_id: str, dtype: Any = np.float32) -> np.ndarray:
        return np.asarray(self.embeddings[self.hash_id_to_idx[hash_id]], dtype=dtype)

    def get_embeddings(self, hash_ids: Sequence[str], dtype: Any = np.float32) -> np.ndarray:
        if not hash_ids:
            return np.empty((0,), dtype=dtype)
        indices = np.array([self.hash_id_to_idx[h] for h in hash_ids], dtype=np.intp)
        return np.asarray(self.embeddings, dtype=dtype)[indices]
