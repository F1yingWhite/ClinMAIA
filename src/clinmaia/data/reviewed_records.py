"""Load result-reviewed research views while preserving the S3 Agent row contract."""

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

from clinmaia.data.agent_records import _validate_row


class ReviewedResearchDataset:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.review = json.loads((self.root / "REVIEW.json").read_text())
        if (
            self.review.get("training_allowed") is not True
            or self.review.get("status") != "RESULT_REVIEWED_RESEARCH_TRAINING"
        ):
            raise ValueError("Research inputs have not completed result review")
        self.rows: list[dict[str, Any]] = []
        self._token_lengths = None
        seen = set()
        with (self.root / "train.jsonl").open() as handle:
            for line in handle:
                row = json.loads(line)
                sample, _, _ = _validate_row(row, authority_root=self.root)
                if sample in seen or row["metadata"]["source_partition"] != "train_specialist":
                    raise ValueError("Duplicate or non-specialist training row")
                seen.add(sample)
                self.rows.append(row)
        counts = dict(Counter(row["metadata"]["task_id"] for row in self.rows))
        if counts != self.review["counts"] or len(self.rows) != self.review["train_rows"]:
            raise ValueError("Training membership differs from reviewed result")
        review_root = Path(self.review["review_root"])
        exclusions = set(json.loads((review_root / "excluded_patients.json").read_text()))
        lineage = {}
        with (review_root / "selection_lineage.jsonl").open() as handle:
            for line in handle:
                row = json.loads(line)
                if row["patient"] in exclusions:
                    raise ValueError("Excluded patient in training selection")
                key = row["task_id"], row["instance_id"]
                if key in lineage:
                    raise ValueError("Duplicate case identity in reviewed training lineage")
                lineage[key] = row["patient"]
        for row in self.rows:
            meta = row["metadata"]
            key = (
                meta.get("source_task_id", meta["task_id"]),
                meta.get("source_task_instance_id", meta["source_instance_id"]),
            )
            if key not in lineage:
                raise ValueError("Training row lacks reviewed patient binding")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = copy.deepcopy(self.rows[index])
        for message in row["messages"]:
            content = message["content"]
            for part in content if isinstance(content, list) else []:
                if part.get("type") == "image":
                    part["image"] = str((self.root / part["image"]).resolve(strict=True))
        if self._token_lengths is not None:
            row["__token_length"] = int(self._token_lengths[index])
        return row

    def set_token_lengths(self, lengths):
        if len(lengths) != len(self.rows) or any(int(n) < 1 for n in lengths):
            raise ValueError("Token lengths do not cover the training view")
        self._token_lengths = lengths

    def authority_record(self):
        return {**self.review, "authority_root": str(self.root), "profile": "s3_general_obstetrics_agent_v1"}
