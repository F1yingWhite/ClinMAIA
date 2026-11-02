"""Final numeric and visual pH model computations from stored artifacts."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import RobustScaler, normalize

from . import temporal_model


def metrics(targets, predictions) -> dict:
    targets = np.asarray(targets, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    if targets.ndim != 1 or predictions.shape != targets.shape or (not len(targets)):
        raise ValueError("pH metrics require matching nonempty one-dimensional arrays")
    if not np.isfinite(targets).all() or not np.isfinite(predictions).all():
        raise ValueError("pH metrics require finite targets and predictions")
    errors = targets - predictions
    nonzero = targets != 0
    mse = float(mean_squared_error(targets, predictions))
    return {
        "n": len(targets),
        "mae": float(mean_absolute_error(targets, predictions)),
        "mse": mse,
        "rmse": mse**0.5,
        "r2": float(r2_score(targets, predictions)) if len(targets) >= 2 else None,
        "mape_percent": float(np.mean(np.abs(errors[nonzero] / targets[nonzero])) * 100) if nonzero.any() else None,
        "prediction_mean": float(predictions.mean()),
        "prediction_std": float(predictions.std()),
        "distinct_predictions_4dp": int(len(np.unique(np.round(predictions, 4)))),
    }


def fit_signal_baseline(signal_features, targets, template):
    if not template.get("models") or any((space != "signal" for space, _ in template["models"])):
        raise ValueError("The frozen signal template must contain only signal models")
    scaler = RobustScaler(quantile_range=(10, 90)).fit(signal_features)
    scaled_features = np.clip(scaler.transform(signal_features), -5, 5)
    models = [clone(estimator).fit(scaled_features, targets) for space, estimator in template["models"]]
    return {"scaler": scaler, "models": models, "prior": float(np.median(targets)), "alpha": template["alpha"]}


def predict_signal_baseline(artifact, signal_features):
    scaled_features = np.clip(artifact["scaler"].transform(signal_features), -5, 5)
    return artifact["prior"] + artifact["alpha"] * (
        np.mean([estimator.predict(scaled_features) for estimator in artifact["models"]], 0) - artifact["prior"]
    )


def transform_pooled_features(state, visual_features, signal_features):
    visual_scaler, pca, signal_scaler = state
    visual_projection = np.clip(pca.transform(visual_scaler.transform(visual_features)), -5, 5)
    signal_projection = np.clip(signal_scaler.transform(signal_features), -5, 5)
    return {
        "visual": visual_projection,
        "signal": signal_projection,
        "fusion": np.concatenate([visual_projection, signal_projection], 1),
    }


def predict_pooled_visual(artifact, visual_features, signal_features):
    return artifact["prior"] + artifact["alpha"] * (
        artifact["model"].predict(
            transform_pooled_features(artifact["state"], visual_features, signal_features)["visual"]
        )
        - artifact["prior"]
    )


def physiology_features(signal_features):
    return np.c_[signal_features[:, 3:21], signal_features[:, 22:40]]


def transform_rank_features(artifact, visual_features, signal_features):
    feature_blocks = []
    space = artifact["space"]
    if "signal" in artifact:
        feature_blocks.append(
            artifact["signal"].transform(signal_features if space == "signal" else physiology_features(signal_features))
        )
    if "visual" in artifact:
        visual_mean = visual_features[:, : visual_features.shape[1] // 3]
        if space == "cosine":
            visual_mean = normalize(visual_mean)
        feature_blocks.append(
            artifact["visual"].transform(artifact["pca"].transform(artifact["scale"].transform(visual_mean)))
        )
    return np.concatenate(feature_blocks, axis=1)


def predict_rank_visual(artifact, visual_features, signal_features):
    baseline_predictions = predict_pooled_visual(artifact["base"], visual_features, signal_features)
    candidate_predictions = artifact["model"].predict(
        transform_rank_features(artifact["transform"], visual_features, signal_features)
    )
    blend_weight = artifact["selection"]["weight"]
    return (1 - blend_weight) * baseline_predictions + blend_weight * candidate_predictions


def transform_physiology_visual(transform_state, features):
    scaler, reducer, latent_scaler = transform_state
    return np.clip(latent_scaler.transform(reducer.transform(scaler.transform(features))), -5, 5)


def predict_visual(artifact, visual_features, signal_features, feature_spaces):
    baseline_predictions = predict_rank_visual(artifact["base"], visual_features, signal_features)
    selection = artifact["selection"]
    candidate_predictions = artifact["model"].predict(
        transform_physiology_visual(artifact["transform"], feature_spaces[selection["space"]])
    )
    return (1 - selection["weight"]) * baseline_predictions + selection["weight"] * candidate_predictions


def predict_reference_signal(artifact, sequences, signal_features):
    outputs = []
    for state in artifact["states"]:
        model = temporal_model.TemporalPHModel()
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            outputs.append(model(torch.as_tensor(sequences)).numpy().astype(float))
    candidate_predictions = np.mean(outputs, 0)
    baseline_predictions = predict_signal_baseline(artifact["base"], signal_features)
    blend_weight = artifact["selection"]["weight"]
    return (1 - blend_weight) * baseline_predictions + blend_weight * candidate_predictions


def predict_experts(artifact, sequences, signal_features):
    baseline_predictions = predict_signal_baseline(artifact["base"], signal_features)
    temporal_predictions = []
    for state in artifact["states"]:
        temporal_expert = temporal_model.TemporalPHModel()
        temporal_expert.load_state_dict(state)
        temporal_expert.eval()
        with torch.no_grad():
            temporal_predictions.append(temporal_expert(torch.as_tensor(sequences)).numpy().astype(float))
    return (baseline_predictions, np.mean(temporal_predictions, 0))


def gate_features(signal_features, baseline_predictions, candidate_predictions):
    return np.c_[
        physiology_features(signal_features),
        baseline_predictions,
        candidate_predictions,
        candidate_predictions - baseline_predictions,
        abs(candidate_predictions - baseline_predictions),
    ]


def predict_gate(artifact, signal_features, baseline_predictions, candidate_predictions):
    weight = np.clip(
        artifact["model"].predict(
            np.clip(
                artifact["scaler"].transform(
                    gate_features(signal_features, baseline_predictions, candidate_predictions)
                ),
                -5,
                5,
            )
        ),
        0,
        1,
    )
    return baseline_predictions + weight * (candidate_predictions - baseline_predictions)


def predict_signal(artifact, sequences, signal_features):
    """Apply the final numeric gate and its selected blend with the stored reference."""
    reference_predictions = predict_reference_signal(artifact["base"], sequences, signal_features)
    baseline_predictions, temporal_predictions = predict_experts(artifact["experts"], sequences, signal_features)
    gated_predictions = predict_gate(artifact["gate"], signal_features, baseline_predictions, temporal_predictions)
    blend_weight = artifact["selection"]["weight"]
    return (1 - blend_weight) * reference_predictions + blend_weight * gated_predictions
