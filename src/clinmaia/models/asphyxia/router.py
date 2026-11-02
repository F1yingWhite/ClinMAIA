import numpy as np

from clinmaia.models.asphyxia.context import context
from clinmaia.models.asphyxia.policies import (
    mask_groups as groups,
    mask_predict,
    probability,
    stratified_predict as basic_predict,
)


class DevelopmentClinicalRouterClassifier:
    """Apply a fitted clinical router; its blended vote score is not a calibrated probability."""

    def __init__(self, baseline, parents, policies, head, parent_n):
        if type(parent_n) is not int or parent_n < 1:
            raise ValueError("parent_n must be positive")
        if any(type(index) is not int or not 0 <= index < parent_n or not models for index, models in parents.items()):
            raise ValueError("Each parent index must refer to a nonempty fitted ensemble")
        for action in head["actions"]:
            if action.get("kind") in {"original_baseline", "constant_negative"}:
                continue
            policy = policies[action["key"]]
            rules = policy.get("parent_rules", []) + policy.get("leaf_rules", []) + policy.get("policies", [])
            if any(rule["parent_index"] not in parents for rule in rules):
                raise ValueError("A policy references a missing fitted parent")
        self.baseline = baseline
        self.parents = parents
        self.policies = policies
        self.head = head
        self.parent_n = parent_n

    def components(self, views):
        if len(views["joint_risk_clinical"]) != len(views["source_dating"]):
            raise ValueError("Clinical and dating views must contain the same ordered cases")
        baseline_score, baseline_details = self.baseline.components(views)
        raw = views["joint_risk_clinical"]
        clinical_context = context(raw)
        row_count = len(raw)
        if np.asarray(baseline_score).shape != (row_count,) or not np.isfinite(baseline_score).all():
            raise ValueError("Baseline score does not match the input rows")
        prior = np.asarray(baseline_details["prior_continuous_score"])
        if prior.shape != (row_count,) or not np.isfinite(prior).all() or ((prior < 0) | (prior > 1)).any():
            raise ValueError("Prior score must contain one finite value in [0, 1] per row")
        parent_probabilities = np.zeros((row_count, self.parent_n))
        for parent_index, models in self.parents.items():
            parent_probabilities[:, parent_index] = np.mean(
                [probability(m, views["source_dating"]) for m in models], axis=0
            )
        clinical_groups = groups(clinical_context, {"density_cut": self.head["density_cut"]})[0]
        score = baseline_score.copy()
        selected = np.full(row_count, -1, int)
        native = np.full(row_count, np.nan)
        thresholds = np.full(row_count, np.nan)
        parent_indices = np.full(row_count, -1, int)
        for group, action in enumerate(self.head["actions"]):
            selected_rows = clinical_groups == group
            if not selected_rows.any() or action.get("kind") == "original_baseline":
                continue
            if action.get("kind") == "constant_negative":
                score[selected_rows] = 0.2 * baseline_details["prior_continuous_score"][selected_rows]
                selected[selected_rows] = -2
                continue
            key = action["key"]
            policy = self.policies[key]
            vote, native_probability, threshold, parent_index = (
                mask_predict if "parent_rules" in policy else basic_predict
            )(policy, parent_probabilities[selected_rows], clinical_context[selected_rows])
            score[selected_rows] = 0.8 * vote + 0.2 * baseline_details["prior_continuous_score"][selected_rows]
            selected[selected_rows] = group
            native[selected_rows] = native_probability
            thresholds[selected_rows] = threshold
            parent_indices[selected_rows] = parent_index
        return score, {
            "classification_vote": score >= 0.5,
            "clinical_group": clinical_groups,
            "selected_rule_group": selected,
            "selected_native_parent_p": native,
            "selected_thresholds": thresholds,
            "selected_parent_indices": parent_indices,
            "parent_native_positive": parent_probabilities,
            "prior_continuous_score": baseline_details["prior_continuous_score"],
            "baseline_p_positive": baseline_score,
            "baseline_member_votes": baseline_details["member_classification_votes"],
        }

    def predict_proba(self, views):
        parent_probabilities, _ = self.components(views)
        return np.column_stack([1 - parent_probabilities, parent_probabilities])

    def predict(self, views):
        return (self.predict_proba(views)[:, 1] >= 0.5).astype(int)
