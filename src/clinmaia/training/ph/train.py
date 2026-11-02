"""Fit the final patient-fold numeric expert gate and preserve the frozen visual branch."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler

from . import data, io, model, temporal_model
from .assets import INTERNAL_PREDICTIONS, MODEL_DIRECTORY, MODEL_REFERENCE, SIGNAL_TEMPLATE

SEEDS = (1301, 1302)


def write_result(name, value):
    io.write_json(MODEL_DIRECTORY, name, value)


def fit_experts(sequences, signal_features, targets, query_sequences, query_signal_features):
    template = io.load_asset(SIGNAL_TEMPLATE, "selected.joblib", required_keys=("models", "alpha"))
    baseline_model = model.fit_signal_baseline(signal_features, targets, template)
    states = []
    temporal_predictions = []
    for seed in SEEDS:
        predictions, state = temporal_model.fit_temporal_expert(sequences, targets, query_sequences, 0.01, seed)
        temporal_predictions.append(predictions)
        states.append(state)
    baseline_predictions = model.predict_signal_baseline(baseline_model, query_signal_features)
    candidate_predictions = np.mean(temporal_predictions, 0)
    return ({"base": baseline_model, "states": states}, baseline_predictions, candidate_predictions)


def crossfit_experts(sequences, signal_features, targets, patient_ids):
    baseline_predictions = np.zeros(len(targets))
    candidate_predictions = np.zeros(len(targets))
    for fit_indices, holdout_indices in GroupKFold(3).split(sequences, targets, patient_ids):
        _, baseline_predictions[holdout_indices], candidate_predictions[holdout_indices] = fit_experts(
            sequences[fit_indices],
            signal_features[fit_indices],
            targets[fit_indices],
            sequences[holdout_indices],
            signal_features[holdout_indices],
        )
    return (baseline_predictions, candidate_predictions)


def fit_gate(estimator, signal_features, targets, baseline_predictions, candidate_predictions):
    delta = candidate_predictions - baseline_predictions
    target = np.clip(
        np.divide(targets - baseline_predictions, delta, out=np.full_like(targets, 0.1), where=abs(delta) > 1e-08), 0, 1
    )
    # Weight gate error by the experts' disagreement and the original pH target.
    weight = np.maximum(abs(delta), 1e-06) * (0.5 + 0.5 * 7.3 / abs(targets))
    weight /= weight.mean()
    scaler = RobustScaler(quantile_range=(10, 90)).fit(
        model.gate_features(signal_features, baseline_predictions, candidate_predictions)
    )
    fitted_model = clone(estimator).fit(
        np.clip(
            scaler.transform(model.gate_features(signal_features, baseline_predictions, candidate_predictions)), -5, 5
        ),
        target,
        sample_weight=weight,
    )
    return {"scaler": scaler, "model": fitted_model}


def validate_nested_cache(cache, folds, train_count, validation_count):
    if cache.get("seeds") != SEEDS:
        raise ValueError("Nested expert cache seeds differ from the final method")
    prepared = cache.get("prepared", [])
    if len(prepared) != len(folds):
        raise ValueError("Nested expert cache outer-fold count differs")
    for fold_number, (saved_fold, expected_fold) in enumerate(zip(prepared, folds, strict=True)):
        if len(saved_fold) != 6:
            raise ValueError(f"Nested expert cache fold {fold_number} lacks fitted predictions")
        fit_indices, held_out, inner_baseline, inner_temporal, outer_baseline, outer_temporal = saved_fold
        if not np.array_equal(fit_indices, expected_fold[0]) or not np.array_equal(held_out, expected_fold[1]):
            raise ValueError(f"Nested expert cache fold {fold_number} member order differs")
        for values in (inner_baseline, inner_temporal):
            io.check_prediction_vector(values, len(fit_indices), f"nested fold {fold_number} inner")
        for values in (outer_baseline, outer_temporal):
            io.check_prediction_vector(values, len(held_out), f"nested fold {fold_number} held-out")
    if len(cache.get("inner", [])) != 2:
        raise ValueError("Nested expert cache lacks the full inner cross-fit predictions")
    for values in cache["inner"]:
        io.check_prediction_vector(values, train_count, "full inner cross-fit")
    for key in ("bval", "cval"):
        io.check_prediction_vector(cache.get(key), validation_count, key)
    if len(cache.get("experts", {}).get("states", [])) != len(SEEDS):
        raise ValueError("Nested expert cache model count differs from the frozen seeds")


def selection_objective(
    targets, predictions, validation_targets, validation_predictions, folds, reference_predictions, reference_validation
):

    def relative_error(fold_targets, candidate_predictions, baseline_predictions):
        candidate_metrics = model.metrics(fold_targets, candidate_predictions)
        baseline_metrics = model.metrics(fold_targets, baseline_predictions)
        return (
            0.5 * candidate_metrics["mae"] / baseline_metrics["mae"]
            + 0.5 * candidate_metrics["mape_percent"] / baseline_metrics["mape_percent"]
        )

    cross_validation_metrics = relative_error(targets, predictions, reference_predictions)
    validation_score = relative_error(validation_targets, validation_predictions, reference_validation)
    worst_fold_score = max(
        (
            relative_error(
                targets[holdout_indices], predictions[holdout_indices], reference_predictions[holdout_indices]
            )
            for fit_indices, holdout_indices in folds
        )
    )
    return 0.45 * cross_validation_metrics + 0.45 * validation_score + 0.1 * worst_fold_score


def train(*, asset_root, output_root, device="cuda"):
    io.configure(asset_root, output_root, device)
    io.prepare_output(MODEL_DIRECTORY)
    torch.set_num_threads(4)
    (
        rows,
        _visual_features,
        signal_features,
        train_indices,
        validation_indices,
        targets,
        validation_targets,
        patient_ids,
    ) = data.read_fit_data()
    sequences = temporal_model.extract_sequences([row["signal_file"] for row in rows])
    folds = list(GroupKFold(4).split(train_indices, targets, patient_ids))
    reference_model = io.load_asset(MODEL_REFERENCE, "model.joblib", required_keys=("signal", "visual"))
    reference_signal_model = reference_model["signal"]
    internal_predictions = io.load_asset(
        INTERNAL_PREDICTIONS,
        "INTERNAL_PREDICTIONS.joblib",
        required_keys=("predictions", "train_ids", "validation_ids"),
    )
    io.check_prediction_cache(
        internal_predictions,
        rows,
        train_indices,
        validation_indices,
        [io.asset_file(SIGNAL_TEMPLATE, "selected.joblib")],
    )
    reference_predictions = np.zeros(len(train_indices))
    template = io.load_asset(SIGNAL_TEMPLATE, "selected.joblib", required_keys=("models", "alpha"))
    for fit_indices, holdout_indices in folds:
        reference_predictions[holdout_indices] = model.predict_signal_baseline(
            model.fit_signal_baseline(signal_features[train_indices[fit_indices]], targets[fit_indices], template),
            signal_features[train_indices[holdout_indices]],
        )
    reference_selection = reference_signal_model["selection"]
    temporal_reference_predictions = np.mean(
        [
            internal_predictions["predictions"][seed, reference_selection["epoch"]][0]
            for seed in reference_selection["seeds"]
        ],
        0,
    )
    reference_predictions = (1 - reference_selection["weight"]) * reference_predictions + reference_selection[
        "weight"
    ] * temporal_reference_predictions
    reference_validation = model.predict_reference_signal(
        reference_signal_model, sequences[validation_indices], signal_features[validation_indices]
    )
    outer_predictions = []
    nested_cache_path = io.output_file(MODEL_DIRECTORY, "NESTED_EXPERTS.joblib")
    if nested_cache_path.exists():
        nested_cache = joblib.load(nested_cache_path)
        io.check_prediction_cache(
            nested_cache,
            rows,
            train_indices,
            validation_indices,
            [io.asset_file(SIGNAL_TEMPLATE, "selected.joblib"), Path(temporal_model.__file__), Path(__file__)],
        )
        validate_nested_cache(nested_cache, folds, len(train_indices), len(validation_indices))
        outer_predictions = nested_cache["prepared"]
        inner_predictions = nested_cache["inner"]
        experts = nested_cache["experts"]
        baseline_validation_predictions = nested_cache["bval"]
        temporal_validation_predictions = nested_cache["cval"]
    else:
        for fold_index, (fit_indices, holdout_indices) in enumerate(folds):
            inner_baseline_predictions, inner_temporal_predictions = crossfit_experts(
                sequences[train_indices[fit_indices]],
                signal_features[train_indices[fit_indices]],
                targets[fit_indices],
                patient_ids[fit_indices],
            )
            _, baseline_predictions, candidate_predictions = fit_experts(
                sequences[train_indices[fit_indices]],
                signal_features[train_indices[fit_indices]],
                targets[fit_indices],
                sequences[train_indices[holdout_indices]],
                signal_features[train_indices[holdout_indices]],
            )
            outer_predictions.append(
                (
                    fit_indices,
                    holdout_indices,
                    inner_baseline_predictions,
                    inner_temporal_predictions,
                    baseline_predictions,
                    candidate_predictions,
                )
            )
            print("completed nested gate outer fold", fold_index, flush=True)
        inner_predictions = crossfit_experts(
            sequences[train_indices], signal_features[train_indices], targets, patient_ids
        )
        experts, baseline_validation_predictions, temporal_validation_predictions = fit_experts(
            sequences[train_indices],
            signal_features[train_indices],
            targets,
            sequences[validation_indices],
            signal_features[validation_indices],
        )
        joblib.dump(
            {
                "prepared": outer_predictions,
                "inner": inner_predictions,
                "experts": experts,
                "bval": baseline_validation_predictions,
                "cval": temporal_validation_predictions,
                "seeds": SEEDS,
                "train_ids": [rows[i]["sample_id"] for i in train_indices],
                "validation_ids": [rows[i]["sample_id"] for i in validation_indices],
                "source_evidence": io.prediction_cache_evidence(
                    rows,
                    train_indices,
                    validation_indices,
                    [io.asset_file(SIGNAL_TEMPLATE, "selected.joblib"), Path(temporal_model.__file__), Path(__file__)],
                ),
            },
            nested_cache_path,
        )
    specs: list[tuple[str, Ridge | ExtraTreesRegressor | HistGradientBoostingRegressor]] = [
        (f"ridge{alpha}", Ridge(alpha=alpha)) for alpha in (10, 100, 1000)
    ]
    specs += [
        (
            f"extra{leaf}",
            ExtraTreesRegressor(
                n_estimators=150,
                min_samples_leaf=leaf,
                criterion="absolute_error",
                max_features=0.7,
                n_jobs=4,
                random_state=1301,
            ),
        )
        for leaf in (20, 50)
    ]
    specs += [
        (
            "boost",
            HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=100,
                max_leaf_nodes=5,
                min_samples_leaf=30,
                l2_regularization=10,
                learning_rate=0.03,
                random_state=1301,
            ),
        )
    ]
    results = []
    best = None
    for name, estimator in specs:
        oof_predictions = np.zeros(len(train_indices))
        for (
            fit_indices,
            holdout_indices,
            inner_baseline_predictions,
            inner_temporal_predictions,
            baseline_predictions,
            candidate_predictions,
        ) in outer_predictions:
            gate = fit_gate(
                estimator,
                signal_features[train_indices[fit_indices]],
                targets[fit_indices],
                inner_baseline_predictions,
                inner_temporal_predictions,
            )
            oof_predictions[holdout_indices] = model.predict_gate(
                gate, signal_features[train_indices[holdout_indices]], baseline_predictions, candidate_predictions
            )
        gate = fit_gate(estimator, signal_features[train_indices], targets, *inner_predictions)
        validation_predictions = model.predict_gate(
            gate, signal_features[validation_indices], baseline_validation_predictions, temporal_validation_predictions
        )
        for blend_weight in (0, 0.1, 0.25, 0.5, 0.75, 1):
            blended_predictions = (1 - blend_weight) * reference_predictions + blend_weight * oof_predictions
            blended_validation = (1 - blend_weight) * reference_validation + blend_weight * validation_predictions
            validation_metrics = model.metrics(validation_targets, blended_validation)
            item = {
                "name": name,
                "weight": blend_weight,
                "score": selection_objective(
                    targets,
                    blended_predictions,
                    validation_targets,
                    blended_validation,
                    folds,
                    reference_predictions,
                    reference_validation,
                ),
                "validation": validation_metrics,
                "cv": model.metrics(targets, blended_predictions),
                "eligible": validation_metrics["prediction_std"] >= 0.005
                and validation_metrics["distinct_predictions_4dp"] >= 5,
            }
            results.append(item)
            if item["eligible"] and (best is None or item["score"] < best["score"]):
                best = item
                selected_signal_model = {
                    "base": reference_signal_model,
                    "experts": experts,
                    "gate": gate,
                    "selection": item,
                    "residuals": targets - blended_predictions,
                }
        print("source gate", name, flush=True)
    io.require_selection(best)
    joblib.dump(
        {"signal": selected_signal_model, "visual": reference_model["visual"]},
        io.output_file(MODEL_DIRECTORY, "model.joblib"),
    )
    write_result("SEARCH.json", results)
    write_result(
        "FROZEN.json",
        {
            "selected": best,
            "train_ids": [rows[i]["sample_id"] for i in train_indices],
            "validation_ids": [rows[i]["sample_id"] for i in validation_indices],
            "train_patients": [rows[i]["patient_id"] for i in train_indices],
            "validation_patients": [rows[i]["patient_id"] for i in validation_indices],
            "source_rows": io.source_members(rows),
            "model_file": io.file_status(io.output_file(MODEL_DIRECTORY, "model.joblib")),
            "fit_uses_test": False,
            "center_input": False,
            "nested_outer_folds": 4,
            "nested_inner_folds": 3,
            "seeds": SEEDS,
        },
    )
    print(json.dumps(best), flush=True)
