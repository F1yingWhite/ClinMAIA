"One fitting split per process; independent patient folds can occupy separate GPUs."

import argparse
import collections
import copy
import json
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from .bilirubin_data import pack as pack_bilirubin
from .blood_loss_data import pack as pack_blood_loss
from .development_selection import metrics, patient_cv_indices, selection_score
from .prepare_distribution_cache import require_context_rows
from .timeseries_data import (
    fitting_manifest,
    patient_key as key,
    read_dataset_manifest,
    read_development_rows,
    read_jsonl,
    require_cached_rows,
    require_disjoint_patients,
    require_teacher_fitting_rows,
    validate_task,
)

if TYPE_CHECKING:
    from .model_moirai_history import HistoryBatch


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Fit one predeclared Moirai candidate on original train/validation only."
    )
    parser.add_argument("--job", required=True, help="Exact job key in the frozen plan")
    parser.add_argument(
        "--plan", type=Path, required=True, help="Frozen candidate plan with train/validation selection_source"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Task's protected train and validation JSONL plus .source_rows.jsonl ledgers",
    )
    parser.add_argument(
        "--cache", type=Path, required=True, help="Development context cache with ordered dataset_manifests"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New protected directory for this job's checkpoints and audits"
    )
    parser.add_argument(
        "--teacher-checkpoint", type=Path, required=True, help="Original-train clinical teacher checkpoint"
    )
    parser.add_argument(
        "--foundation-checkpoint",
        type=Path,
        required=True,
        help="Moirai directory containing config.json and model.safetensors",
    )
    parser.add_argument(
        "--observation-labels",
        type=Path,
        required=True,
        help="Protected train interval labels with adjacent .manifest.json dataset/source binding (hours)",
    )
    parser.add_argument(
        "--fold-manifest", type=Path, help="FOLDS.json for train-patient CV jobs; requires exact train dataset manifest"
    )
    parser.add_argument(
        "--reference-cache", type=Path, help="M4-07 original teacher predictions, with exact train/validation manifests"
    )
    return parser.parse_args(argv)


def load_job(args):
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if plan["selection_source"] not in ("train", "validation", "train_patient_cv"):
        raise ValueError("Candidate selection must use original train/validation only")
    job = plan["jobs"][args.job]
    validate_task(job["task"])
    if job["fold"] is not None and job["task"] != "M5-04":
        raise ValueError("This worker's nested patient folds are defined only for M5-04")
    if job["fold"] is not None and args.fold_manifest is None:
        raise ValueError("A CV job requires --fold-manifest")
    if job["task"] == "M4-07" and args.reference_cache is None:
        raise ValueError("M4-07 requires --reference-cache for its frozen teacher predictions")
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing job: {args.output_dir}")
    for path in (
        args.teacher_checkpoint,
        args.cache,
        args.observation_labels,
        args.foundation_checkpoint / "config.json",
        args.foundation_checkpoint / "model.safetensors",
        *([args.fold_manifest] if job["fold"] is not None else []),
        *([args.reference_cache] if job["task"] == "M4-07" else []),
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    return job


def read_fitting_partitions(args, job):
    task = job["task"]
    rows = read_development_rows(args.data_dir, "train.jsonl", task)
    manifest = read_dataset_manifest(args.data_dir / "train.jsonl", rows, task)
    cached = torch.load(args.cache, map_location="cpu", weights_only=False)
    require_cached_rows(cached, "train", manifest)
    features = cached["train"]
    require_context_rows(features, rows, task)
    if job["fold"] is None:
        validation_name = "validation.jsonl" if task == "M4-07" else "val.jsonl"
        stop = read_development_rows(args.data_dir, validation_name, task)
        validation_manifest = read_dataset_manifest(args.data_dir / validation_name, stop, task)
        require_cached_rows(cached, "validation", validation_manifest)
        require_context_rows(cached["val"], stop, task)
        fit_ids, stop_ids, outer_ids = list(range(len(rows))), None, []
        fit_rows, outer = rows, []
        fit_features, stop_features = features, cached["val"]
    else:
        folds_document = json.loads(args.fold_manifest.read_text(encoding="utf-8"))
        require_cached_rows(folds_document, "train", manifest)
        fit_ids, stop_ids, outer_ids = patient_cv_indices(rows, folds_document["patient_folds"], job["fold"])
        fit_rows, stop, outer = ([rows[i] for i in ids] for ids in (fit_ids, stop_ids, outer_ids))
        fit_features, stop_features = features[fit_ids], features[stop_ids]
    require_disjoint_patients(fit_rows, stop, outer)
    return cached, fit_rows, stop, outer, fit_ids, outer_ids, fit_features, stop_features


def observation_bounds(path: Path, rows: list[dict], original_train_manifest: dict, device: str) -> torch.Tensor:
    label_rows = read_jsonl(path)
    manifest_path = path.with_suffix(".manifest.json")
    if not manifest_path.is_file():
        raise ValueError(
            f"{manifest_path}: observation-time labels need reviewed dataset/source binding before migration"
        )
    label_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if label_manifest.get("schema") != "timeseries_observation_labels_v1" or label_manifest.get("unit") != "hours":
        raise ValueError(f"{manifest_path}: expected observation label schema and hours unit")
    if label_manifest.get("dataset_manifest") != original_train_manifest or label_manifest.get("rows") != label_rows:
        raise ValueError(
            f"{manifest_path}: labels differ from their reviewed original dataset, source evidence or ordered rows"
        )
    labels = {row["sample_id"]: row for row in label_rows}
    if len(labels) != len(label_rows):
        raise ValueError(f"{path}: duplicate observation-time label identifiers")
    if set(labels) != {row["sample_id"] for row in original_train_manifest["rows"]}:
        raise ValueError(f"{path}: observation-time labels must cover exactly the reviewed original train rows")
    values = [[labels[row["sample_id"]]["lower_hours"], labels[row["sample_id"]]["upper_hours"]] for row in rows]
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for pair in values for value in pair):
        raise ValueError(f"{path}: follow-up intervals must be numeric hours, not boolean values")
    bounds = torch.tensor(values, device=device)
    if not torch.isfinite(bounds).all() or (bounds < 0).any() or (bounds[:, 1] < bounds[:, 0]).any():
        raise ValueError(f"{path}: invalid supervised follow-up interval bounds")
    return bounds


def point_and_gap_loss(prediction, lag, target, bounds, config, task, positive_fraction):
    error = abs(prediction - target)
    relative = (
        torch.where(target > 0, error / target.abs().clamp_min(1e-8), torch.zeros_like(error)) / positive_fraction
    )
    point = (1 - config["relative_weight"]) * error / (100 if task == "M4-07" else 200) + config[
        "relative_weight"
    ] * relative
    lower, upper = torch.log1p(bounds).unbind(-1)
    log_lag = torch.log1p(lag)
    interval_error = 0.02 * (
        functional.softplus((lower - log_lag) / 0.02) + functional.softplus((log_lag - upper) / 0.02)
    )
    return point + config["gap_weight"] * interval_error


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    torch.set_num_threads(2)
    job = load_job(args)
    task, c = job["task"], job["config"]
    cached, fitrows, stop, outer, fitids, outerids, fitfeat, stopfeat = read_fitting_partitions(args, job)
    features = cached["train"]
    fit_manifest = fitting_manifest(cached["dataset_manifests"]["train"], fitrows)
    teacher = torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=False)
    require_teacher_fitting_rows(teacher, fit_manifest)
    # Reject stale label artifacts before allocating a model or creating output.
    fitting_bounds = observation_bounds(args.observation_labels, fitrows, cached["dataset_manifests"]["train"], "cpu")
    device = "cuda"
    free, total = torch.cuda.mem_get_info()
    if free <= 3 * 2**30:
        raise RuntimeError("GPU free memory below 3 GiB admission guard")
    torch.cuda.set_per_process_memory_fraction(6 * 2**30 / total)
    dest = args.output_dir
    dest.mkdir(parents=True, exist_ok=False)

    def data(rr, ff) -> "HistoryBatch":
        tensors = pack_blood_loss(rr, cached["channels"]) if task == "M4-07" else pack_bilirubin(rr)
        x, mask, scale = tensors[:3]
        y = tensors[-1]
        return x.to(device), mask.to(device), scale.to(device), ff.to(device), y.to(device)

    tr = data(fitrows, fitfeat)
    va = data(stop, stopfeat)
    vy = va[-1].cpu().numpy()
    counts = collections.Counter(key(r) for r in fitrows)
    w = (
        torch.tensor([1 / counts[key(r)] for r in fitrows], device=device)
        if task == "M5-04"
        else torch.ones(len(fitrows), device=device)
    )
    w /= w.mean()
    bm = metrics(vy, np.array([r["input"]["history"][-1]["bleeding_ml" if task == "M4-07" else "value"] for r in stop]))
    torch.manual_seed(c["seed"])
    from .model_moirai_history import (
        AdaptiveLevelHead,
        BalancedObservationHead,
        Model as Adapted,
        predict,
        truncate_history,
    )
    from .model_prototype_time import PrototypeTimeHead

    m = Adapted(
        task, c["scope"], head_design=c.get("head_design", "legacy"), checkpoint_dir=args.foundation_checkpoint
    ).cuda()
    state = teacher["state"]
    m.initialize_clinical(state, c["freeze_clinical"])
    m.head.correction_scale = c["correction_scale"]
    if isinstance(m.head, BalancedObservationHead):
        m.head.set_normalization(*tr[:3])
    if isinstance(m.head, PrototypeTimeHead):
        nn.init.constant_(cast(nn.Linear, m.head.memory_blend[-1]).bias, c.get("memory_blend_bias", -3.0))
    if isinstance(m.head, AdaptiveLevelHead):
        nn.init.constant_(cast(nn.Linear, m.head.blend_readout[-1]).bias, c.get("level_blend_bias", -4.0))
    gapbounds = fitting_bounds.to(device)
    if task == "M4-07":
        reference_cache = torch.load(args.reference_cache, map_location="cpu", weights_only=False)
        for split in ("train", "validation"):
            require_cached_rows(reference_cache, split, cached["dataset_manifests"][split])
        if len(reference_cache["old_train"]) != len(features) or len(reference_cache["old_val"]) != len(stop):
            raise ValueError("Teacher prediction count differs from its reviewed development rows")
        reference = reference_cache["old_train"][fitids].to(device)
        oldstop = reference_cache["old_val"].numpy()
    else:
        if c.get("fixed_clinical_reference", False):
            m.head.clinical.eval()

            def clinical_reference(tensors):
                with torch.no_grad():
                    return torch.cat(
                        [
                            m.head.clinical(tensors[0][i : i + 128], tensors[1][i : i + 128], tensors[2][i : i + 128])
                            for i in range(0, len(tensors[0]), 128)
                        ]
                    )

            reference = clinical_reference(tr)
            oldstop = clinical_reference(va).cpu().numpy()
        else:
            reference = torch.tensor(predict(m, tr), device=device)
            oldstop = predict(m, va)
    if c.get("density_exponent", 0) > 0:
        from .training_input_density import density_weights

        density, audit = density_weights(tr[0], tr[1], tr[2], task, c["density_exponent"], c["seed"])
        w = w * density
        w /= w.mean()
        (dest / "TRAIN_INPUT_DENSITY_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    focus = torch.zeros(len(fitrows), device=device)
    singleton_probability = torch.zeros_like(focus)
    if (
        c.get("profile_focus_strength", 0) > 0
        or c.get("profile_development_selection", False)
        or c.get("focused_replay_weight", 0) > 0
    ):
        from .training_profile_focus import focus_scores, mixture_weights

        focus, audit = focus_scores(fitrows, task, device)
        oldw = w.clone()
        w = mixture_weights(w, focus, c["profile_focus_strength"])
        singleton_probability = c.get("focused_singleton_probability", 0.0) * focus / focus.max().clamp_min(1e-8)
        audit.update(
            strength=c["profile_focus_strength"],
            natural_loss_fraction=0.5,
            all_original_fit_rows_retained=True,
            weight_quantiles=w.quantile(torch.tensor([0.0, 0.5, 0.9, 0.99, 1.0], device=device)).tolist(),
            focused_singleton_max=float(singleton_probability.max()),
            fit_sample_ids=[row["sample_id"] for row in fitrows],
        )
        (dest / "TRAIN_PROFILE_FOCUS_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
        (dest / "FITTING_WEIGHTS.jsonl").write_text(
            "".join(
                json.dumps(
                    {
                        "sample_id": r["sample_id"],
                        "focus_score": float(sc),
                        "training_weight": float(ww),
                        "base_weight": float(bw),
                        "singleton_augmentation_probability": float(pp),
                    }
                )
                + "\n"
                for r, sc, ww, bw, pp in zip(
                    fitrows, focus.cpu(), w.cpu(), oldw.cpu(), singleton_probability.cpu(), strict=True
                )
            )
        )
    if c.get("profile_development_selection", False):
        from .training_profile_focus import development_focus_weights, weighted_metrics

        audit["sharp_profile_development"] = c.get("sharp_profile_development", False)
        (dest / "TRAIN_PROFILE_FOCUS_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
        stop_weights = development_focus_weights(stop, task, audit, pure=c.get("sharp_profile_development", False))
        profile_baseline = weighted_metrics(vy, oldstop, stop_weights)
    patient_codes = None
    if isinstance(m.head, PrototypeTimeHead):
        from .model_prototype_time import initialize_patient_memory

        assert not ({key(r) for r in fitrows} & {key(r) for r in stop + outer})
        patient_codes, bank_audit = initialize_patient_memory(
            m,
            tr,
            fitrows,
            focus,
            c["seed"],
            c["memory_focus_fraction"],
            c.get("memory_focus_power", 2.0),
            gap_bounds=gapbounds,
        )
        (dest / "TRAIN_MEMORY_AUDIT.json").write_text(json.dumps(bank_audit, indent=2) + "\n")
    replay_weight = c.get("focused_replay_weight", 0.0)
    replay_counts = torch.zeros(len(fitrows), dtype=torch.long, device=device)
    if replay_weight > 0:
        from .training_profile_focus import replay_probabilities

        assert 0 < replay_weight <= 0.5
        replay_probs = replay_probabilities(oldw, focus, c["focused_replay_power"])
        (dest / "REPLAY_AUDIT.json").write_text(
            json.dumps(
                {
                    "fit_rows": len(fitrows),
                    "fit_only": True,
                    "patient_base_weights_preserved": True,
                    "supervised_fit_score_power": c["focused_replay_power"],
                    "loss_fraction": replay_weight,
                    "original_loss_fraction": 1 - replay_weight,
                    "external_inputs_or_targets_used": False,
                    "all_original_fit_rows_retained": True,
                    "suffix_choices": [1, 2, 4] if task == "M4-07" else [1],
                    "labels_or_anchor_changed": False,
                    "replay_channel_dropout": c.get("replay_channel_dropout", c.get("channel_dropout", 0.0)),
                    "teacher_frozen": c["freeze_clinical"],
                    "teacher_reliability_power": c.get("reliability_power", 1.0),
                    "probability_quantiles": replay_probs.quantile(
                        torch.tensor([0.0, 0.5, 0.9, 0.99, 1.0], device=device)
                    ).tolist(),
                },
                indent=2,
            )
            + "\n"
        )
        (dest / "REPLAY_PROBABILITIES.jsonl").write_text(
            "".join(
                json.dumps({"sample_id": r["sample_id"], "probability": float(p)}) + "\n"
                for r, p in zip(fitrows, replay_probs.cpu(), strict=True)
            )
        )
    if c.get("suffix_development_selection", False):
        stop_suffix = (
            *truncate_history(
                *va[:-1],
                task,
                0.0,
                1.0 if task == "M4-07" and c.get("sharp_profile_development", False) else 0.0,
                suffix_counts=torch.ones(len(stop), device=device),
            ),
            va[-1],
        )
    synthetic_weight = c.get("synthetic_loss_weight", 0.0)
    synthetic_counts = None
    if synthetic_weight > 0:
        from .prepare_distribution_cache import contexts
        from .training_trajectory_synthesis import save, synthesize

        assert 0 < synthetic_weight <= 0.5
        synthetic_rows, synthetic_bounds, synthetic_parents, synthetic_audit = synthesize(
            fitrows,
            task,
            focus.cpu().numpy(),
            gapbounds.cpu().numpy(),
            c["seed"] + 901,
            size=c.get("synthetic_pool_size", 2048),
            focus_fraction=c.get("synthetic_focus_fraction", 0.75),
            focus_power=c.get("synthetic_focus_power", 2.0),
            space=c.get("synthetic_value_space", "log"),
            singleton_fraction=c.get("synthetic_singleton_fraction", 0.75),
        )
        assert not (
            {k for r in synthetic_rows for k in r["synthesis"]["parent_patient_keys"]} & {key(r) for r in stop + outer}
        )
        syn = data(synthetic_rows, contexts(synthetic_rows, task))
        synbounds = torch.tensor(synthetic_bounds, dtype=torch.float32, device=device)
        synparents = torch.tensor(synthetic_parents, dtype=torch.long, device=device)
        synexcluded = patient_codes[synparents] if patient_codes is not None else None
        synthetic_counts = torch.zeros(len(synthetic_rows), dtype=torch.long, device=device)
        synthetic_audit.update(
            loss_fraction=synthetic_weight,
            all_original_fit_rows_retained=True,
            both_parent_patients_excluded_from_memory=patient_codes is not None,
            stop_and_outer_patients_absent=True,
        )
        save(dest, synthetic_rows, synthetic_bounds, synthetic_audit)
    protection = None
    if c.get("risk_protection_strength", 0) > 0:
        from .training_soft_risk_protection import SoftRiskProtection, development_regret

        protection = SoftRiskProtection(fitrows, task, w, tr[-1], reference, step=c.get("risk_dual_step", 0.1))
        (dest / "SOFT_RISK_AUDIT.json").write_text(json.dumps(protection.audit, indent=2) + "\n")
    bm = metrics(vy, oldstop)
    ema = copy.deepcopy(m)
    encoder = [p for p in m.foundation.parameters() if p.requires_grad]
    heads = [p for name, p in m.named_parameters() if p.requires_grad and not name.startswith("foundation.")]
    opt = torch.optim.AdamW(
        [{"params": encoder, "lr": c["encoder_lr"]}, {"params": heads, "lr": c["learning_rate"]}], weight_decay=0.01
    )
    best = 1e9
    stall = 0
    positive = (tr[-1] > 0).float().mean()
    if positive <= 0:
        raise ValueError("Frozen relative-loss normalization requires positive fitting outcomes")
    gradient = False
    # Only this fitting split's targets determine the teacher regularization weight.
    reliability = (
        torch.exp(-2 * abs(reference - tr[-1]) / (tr[-1].abs() + tr[2]).clamp_min(1))
        if c.get("reliability_distillation", False)
        else torch.ones_like(reference)
    )
    reliability = reliability.pow(c.get("reliability_power", 1.0))
    fixed_final_epochs = job.get("fixed_final_epochs")
    if fixed_final_epochs is not None:
        assert task == "M5-04" and job.get("final_refit") and job["fold"] is None and 1 <= fixed_final_epochs <= 100
        (dest / "FIXED_REFIT_BUDGET.json").write_text(json.dumps(job["refit_budget_audit"], indent=2) + "\n")
    for epoch in range(1, (fixed_final_epochs or c.get("epochs", 100)) + 1):
        m.train()
        for ids in torch.randperm(len(fitrows), device=device).split(1024 if task == "M4-07" else 128):
            original = tr[0][ids], tr[1][ids], tr[2][ids], tr[3][ids]
            aug = truncate_history(
                *original,
                task,
                c["history_dropout"],
                c.get("channel_dropout", 0.0),
                singleton_probability=singleton_probability[ids]
                if c.get("focused_singleton_probability", 0) > 0
                else None,
            )
            y = tr[-1][ids]
            predictions: list[torch.Tensor] = []
            losses = []
            for inputs in (
                (original, aug) if c["history_dropout"] > 0 or c.get("channel_dropout", 0) > 0 else (original,)
            ):
                prediction, lag = m(
                    *inputs, return_aux=True, exclude_patient=patient_codes[ids] if patient_codes is not None else None
                )
                point = point_and_gap_loss(prediction, lag, y, gapbounds[ids], c, task, positive)
                if len(predictions) == 0:
                    point = (
                        point
                        + c["distillation"]
                        * reliability[ids]
                        * (torch.log1p(prediction) - torch.log1p(reference[ids])).square()
                    )
                predictions.append(prediction)
                losses.append((point * w[ids]).mean())
            loss = torch.stack(losses).mean()
            if protection is not None:
                loss = loss + c["risk_protection_strength"] * protection.penalty(predictions[0], ids)
            if replay_weight > 0:
                rid = torch.multinomial(
                    replay_probs, min(len(ids), c.get("focused_replay_batch", 256)), replacement=True
                )
                replay_counts.add_(torch.bincount(rid, minlength=len(fitrows)))
                replay_original = tr[0][rid], tr[1][rid], tr[2][rid], tr[3][rid]
                choices = torch.tensor([1, 2, 4] if task == "M4-07" else [1], device=device)
                keep = choices[torch.randint(len(choices), (len(rid),), device=device)]
                replay_suffix = truncate_history(
                    *replay_original,
                    task,
                    0.0,
                    c.get("replay_channel_dropout", c.get("channel_dropout", 0.0)),
                    suffix_counts=keep,
                )
                ry = tr[-1][rid]
                replay_losses = []
                for inputs in (replay_original, replay_suffix):
                    rp, rlag = m(
                        *inputs,
                        return_aux=True,
                        exclude_patient=patient_codes[rid] if patient_codes is not None else None,
                    )
                    point = point_and_gap_loss(rp, rlag, ry, gapbounds[rid], c, task, positive)
                    replay_losses.append(point.mean())
                loss = (1 - replay_weight) * loss + replay_weight * torch.stack(replay_losses).mean()
            if synthetic_weight > 0:
                assert synthetic_counts is not None
                si = torch.randint(
                    len(synthetic_rows), (min(len(ids), c.get("synthetic_batch_size", 128)),), device=device
                )
                synthetic_counts.add_(torch.bincount(si, minlength=len(synthetic_rows)))
                sinputs = syn[0][si], syn[1][si], syn[2][si], syn[3][si]
                sinputs = truncate_history(*sinputs, task, 0.0, c.get("synthetic_channel_dropout", 0.0))
                sy = syn[-1][si]
                sp, slag = m(
                    *sinputs, return_aux=True, exclude_patient=synexcluded[si] if synexcluded is not None else None
                )
                spositive = (syn[-1] > 0).float().mean()
                if spositive <= 0:
                    raise ValueError("Synthetic relative-loss normalization requires positive outcomes")
                sloss = point_and_gap_loss(sp, slag, sy, synbounds[si], c, task, spositive)
                loss = (1 - synthetic_weight) * loss + synthetic_weight * sloss.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1)
            gradient |= any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in m.head.lag_head.parameters())
            opt.step()
            with torch.no_grad():
                for a, b in zip(ema.parameters(), m.parameters(), strict=True):
                    if b.requires_grad:
                        a.mul_(0.95).add_(b, alpha=0.05)
        stop_pred = predict(ema, va)
        met = metrics(vy, stop_pred)
        natural_score = selection_score(met, bm)
        score = natural_score
        extra = {}
        if c.get("profile_development_selection", False):
            pm = weighted_metrics(vy, stop_pred, stop_weights)
            profile_score = selection_score(pm, profile_baseline)
            score = 0.5 * natural_score + 0.5 * profile_score
            extra = {
                "validation_profile": pm,
                "profile_baseline": profile_baseline,
                "natural_validation_score": natural_score,
                "profile_validation_score": profile_score,
                "selection": "50 percent natural and 50 percent fit-statistic focused development metrics only",
            }
            if c.get("suffix_development_selection", False):
                sm = weighted_metrics(vy, predict(ema, stop_suffix), stop_weights)
                suffix_score = selection_score(sm, profile_baseline)
                score = 0.5 * natural_score + 0.25 * profile_score + 0.25 * suffix_score
                extra.update(
                    validation_suffix=sm,
                    suffix_validation_score=suffix_score,
                    selection="50 percent natural, 25 percent focused full history, 25 percent focused singleton history; original development only",
                )
        if protection is not None:
            surcharge, riskdev = development_regret(stop, task, stop_pred, oldstop, protection.audit)
            score += c.get("risk_development_weight", 1.0) * surcharge
            extra.update(validation_risk_protection=riskdev)
            (dest / "SOFT_RISK_LIVE.json").write_text(
                json.dumps(dict(epoch=epoch, **protection.end_epoch()), indent=2) + "\n"
            )
        if fixed_final_epochs is not None:
            best = score
            stall = 0
            state = copy.deepcopy({k: v.cpu() for k, v in ema.state_dict().items()})
            record = dict(
                epoch=epoch,
                validation=met,
                score=score,
                **extra,
                checkpoint_selection="fixed original-train patient-CV update budget; validation diagnostic only",
                fixed_final_epochs=fixed_final_epochs,
            )
        elif score < best - 1e-5:
            best = score
            stall = 0
            state = copy.deepcopy({k: v.cpu() for k, v in ema.state_dict().items()})
            record = dict(epoch=epoch, validation=met, score=score, **extra)
        else:
            stall += 1
        (dest / "LIVE.json").write_text(
            json.dumps({"epoch": epoch, "validation": met, "best": record}, indent=2) + "\n"
        )
        if fixed_final_epochs is None and stall >= 12:
            break
    assert gradient
    m.load_state_dict(state)
    torch.save(
        {
            "full_state": state,
            "encoder_state": {k: v.cpu() for k, v in m.foundation.state_dict().items()},
            "config": c,
            "task": task,
            "prior_dim": 521,
            "record": record,
            "model_count": 1,
            "dataset_manifests": cached["dataset_manifests"],
            "fitting_manifest": fit_manifest,
            "fitting_sample_ids": [row["sample_id"] for row in fitrows],
        },
        dest / "model.pt",
    )
    pred = predict(m, va)
    if outer:
        pp = predict(m, data(outer, features[outerids]))
        (dest / "oof.jsonl").write_text(
            "".join(
                json.dumps({"sample_id": r["sample_id"], "prediction": float(p)}) + "\n"
                for r, p in zip(outer, pp, strict=True)
            )
        )
        if c.get("suffix_development_selection", False):
            oo = data(outer, features[outerids])
            ss = (*truncate_history(*oo[:-1], task, 0.0, suffix_counts=torch.ones(len(outer), device=device)), oo[-1])
            sp = predict(m, ss)
            (dest / "oof_suffix.jsonl").write_text(
                "".join(
                    json.dumps({"sample_id": r["sample_id"], "prediction": float(p)}) + "\n"
                    for r, p in zip(outer, sp, strict=True)
                )
            )
    else:
        (dest / "validation_predictions.jsonl").write_text(
            "".join(
                json.dumps({"sample_id": r["sample_id"], "prediction": float(p)}) + "\n"
                for r, p in zip(stop, pred, strict=True)
            )
        )
    (dest / "HISTORY_AUGMENTATION_AUDIT.json").write_text(
        json.dumps(
            {
                "fit_samples_only": True,
                "fit_patient_keys": sorted({key(row) for row in fitrows}),
                "original_targets_unchanged": True,
                "anchor_unchanged": True,
                "last_observation_preserved": True,
                "probability": c["history_dropout"],
                "channel_dropout": c.get("channel_dropout", 0.0),
                "inference_augmentation": False,
            },
            indent=2,
        )
        + "\n"
    )
    if replay_weight > 0:
        (dest / "ACTUAL_REPLAY_COUNTS.jsonl").write_text(
            "".join(
                json.dumps({"sample_id": r["sample_id"], "focused_replay_count": int(n)}) + "\n"
                for r, n in zip(fitrows, replay_counts.cpu(), strict=True)
            )
        )
    if synthetic_weight > 0:
        assert synthetic_counts is not None
        (dest / "ACTUAL_SYNTHETIC_COUNTS.jsonl").write_text(
            "".join(
                json.dumps({"sample_id": r["sample_id"], "synthetic_training_count": int(n)}) + "\n"
                for r, n in zip(synthetic_rows, synthetic_counts.cpu(), strict=True)
            )
        )
    record.update(
        config=c,
        task=task,
        fold=job["fold"],
        train_rows=len(fitrows),
        stop_rows=len(stop),
        outer_rows=len(outer),
        gradient_verified=True,
        trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),
        total_parameters=sum(p.numel() for p in m.parameters()),
    )
    (dest / "RESULT.json").write_text(json.dumps(record, indent=2) + "\n")
    (dest / "DONE").write_text("training completed\n")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
