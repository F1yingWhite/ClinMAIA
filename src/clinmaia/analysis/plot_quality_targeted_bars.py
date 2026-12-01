from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from clinmaia.config import find_repository_root as find_repo_root
from clinmaia.constants import TASK_KEYS

np: Any
plt: Any


def load_plot_dependencies() -> None:
    """Import plotting dependencies only when a figure is actually generated."""
    global np, plt
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot
    import numpy as numpy_module

    np = numpy_module
    plt = pyplot


def _default_root() -> Path:
    try:
        return find_repo_root(Path(__file__))
    except FileNotFoundError:
        return Path.cwd()


ROOT = _default_root()
DEFAULT_EVAL_DIR = ROOT / "outputs" / "eval"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "figures"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    file_name: str


@dataclass(frozen=True)
class TaskSpec:
    key: str
    label: str
    metric_label: str
    direction: str
    value_fn: Callable[[dict[str, Any]], float | None]


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def metric_value(metrics: dict[str, Any], key: str) -> float | None:
    return safe_float(metrics.get(key))


def mean_metric(metrics: dict[str, Any], keys: list[str]) -> float | None:
    values = [metric_value(metrics, key) for key in keys]
    valid = [value for value in values if value is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)


TASKS = [
    TaskSpec(
        "M1-04",
        "M1-04 Blood pressure",
        "Mean R2",
        "high",
        lambda m: mean_metric(m, ["r2_sbp", "r2_dbp"]),
    ),
    TaskSpec(
        "M1-02",
        "M1-02 Insulin",
        "F1",
        "high",
        lambda m: metric_value(m, "f1_insulin_start"),
    ),
    TaskSpec(
        "M3-02",
        "M3-02 Fetal growth",
        "Mean R2",
        "high",
        lambda m: mean_metric(m, ["r2_bpd", "r2_hc", "r2_ac", "r2_fl"]),
    ),
    TaskSpec(
        "M3-03",
        "M3-03 UA flow",
        "Mean R2",
        "high",
        lambda m: mean_metric(m, ["r2_sd", "r2_pi"]),
    ),
    TaskSpec(
        "M4-03",
        "M4-03 CTG grading",
        "Macro-F1",
        "high",
        lambda m: metric_value(m, "macro_f1_ctg_grade"),
    ),
    TaskSpec("M4-04", "M4-04 Acidosis", "pH MAE", "low", lambda m: metric_value(m, "mae_ph")),
    TaskSpec(
        "M4-01",
        "M4-01 Delivery",
        "Macro-F1",
        "high",
        lambda m: metric_value(m, "macro_f1_delivery_outcome_type"),
    ),
    TaskSpec(
        "M4-07",
        "M4-07 Bleeding",
        "MAE",
        "low",
        lambda m: metric_value(m, "mae_bleeding_ml"),
    ),
    TaskSpec("M5-01", "M5-01 Apgar", "MAE", "low", lambda m: metric_value(m, "mae_apgar_1m")),
    TaskSpec(
        "M5-02",
        "M5-02 Asphyxia",
        "Macro-F1",
        "high",
        lambda m: metric_value(m, "macro_f1_asphyxia_risk_label"),
    ),
    TaskSpec(
        "M5-04",
        "M5-04 Bilirubin",
        "MAE",
        "low",
        lambda m: metric_value(m, "mae_bilirubin"),
    ),
]


MODEL_SPECS = [
    ModelSpec(
        "qwen35_4b_quality_targeted_lora",
        "Ours 4B",
        "qwen35_4b_quality_targeted_lora_full_vllm.json",
    ),
    ModelSpec(
        "qwen3_vl_4b_base",
        "Qwen3-VL 4B",
        "qwen3_vl_4b_quality_targeted_base_full_vllm.json",
    ),
    ModelSpec(
        "qwen3_vl_8b_base",
        "Qwen3-VL 8B",
        "qwen3_vl_8b_quality_targeted_base_full_vllm.json",
    ),
    ModelSpec("qwen3_30b_base", "Qwen3 30B", "qwen3_30b_quality_targeted_full.json"),
    ModelSpec("qwen25_vl_7b_base", "Qwen2.5-VL 7B", "qwen25_vl_7b_quality_targeted_full.json"),
    ModelSpec(
        "qwen25_vl_32b_base",
        "Qwen2.5-VL 32B",
        "qwen25_vl_32b_quality_targeted_full.json",
    ),
    ModelSpec(
        "internvl25_8b_base",
        "InternVL2.5 8B",
        "internvl25_8b_quality_targeted_full.json",
    ),
    ModelSpec("internvl3_8b_base", "InternVL3 8B", "internvl3_8b_quality_targeted_full.json"),
    ModelSpec("hulu_med_4b_base", "Hulu-Med 4B", "hulu_med_4b_quality_targeted_full.json"),
    ModelSpec("hulu_med_14b_base", "Hulu-Med 14B", "hulu_med_14b_quality_targeted_full.json"),
    ModelSpec(
        "internvl3_14b_base",
        "InternVL3 14B",
        "internvl3_14b_quality_targeted_full.json",
    ),
    ModelSpec(
        "internvl3_38b_base",
        "InternVL3 38B",
        "internvl3_38b_quality_targeted_full.json",
    ),
    ModelSpec(
        "huatuogpt_v_34b_base",
        "HuatuoGPT-V 34B",
        "huatuogpt_v_34b_quality_targeted_full.json",
    ),
    ModelSpec("lingshu_32b_base", "LingShu 32B", "lingshu_32b_quality_targeted_full.json"),
    ModelSpec("hulu_med_32b_base", "Hulu-Med 32B", "hulu_med_32b_quality_targeted_full.json"),
]


MODEL_COLORS = {
    "qwen35_4b_quality_targeted_lora": "#f39c35",
    "qwen3_vl_4b_base": "#83b6dc",
    "qwen3_vl_8b_base": "#5b8ec0",
    "qwen3_30b_base": "#5ac8c8",
    "qwen25_vl_7b_base": "#4c78e6",
    "qwen25_vl_32b_base": "#7aa6ff",
    "internvl25_8b_base": "#8fd2a8",
    "internvl3_8b_base": "#2db27d",
    "hulu_med_4b_base": "#9b6fe8",
    "hulu_med_14b_base": "#b98df4",
    "internvl3_14b_base": "#43a174",
    "internvl3_38b_base": "#1b7a55",
    "huatuogpt_v_34b_base": "#6c7a89",
    "lingshu_32b_base": "#a66f5b",
    "hulu_med_32b_base": "#774eaa",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot quality-targeted task bar charts from eval JSON files.")
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--models-config",
        type=Path,
        default=None,
        help="Optional JSON file listing [{key, label, file_name, color?}] entries to plot.",
    )
    return parser.parse_args(argv)


def load_model_specs(config_path: Path | None) -> tuple[list[ModelSpec], dict[str, str]]:
    if config_path is None:
        return list(MODEL_SPECS), dict(MODEL_COLORS)
    entries = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Model config must be a non-empty JSON list: {config_path}")
    specs: list[ModelSpec] = []
    colors = dict(MODEL_COLORS)
    for item in entries:
        if not isinstance(item, dict) or not {"key", "label", "file_name"} <= set(item):
            raise ValueError(f"Each model spec requires key, label and file_name: {config_path}")
        spec = ModelSpec(str(item["key"]), str(item["label"]), str(item["file_name"]))
        specs.append(spec)
        if isinstance(item.get("color"), str) and item["color"]:
            colors[spec.key] = item["color"]
    return specs, colors


def load_model_result(eval_dir: Path, spec: ModelSpec) -> dict[str, Any] | None:
    path = eval_dir / spec.file_name
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return cast(dict[str, Any] | None, data.get("model_results", {}).get(spec.key))


def collect_scores(
    eval_dir: Path,
    model_specs: list[ModelSpec] | None = None,
) -> tuple[list[ModelSpec], dict[str, dict[str, float | None]]]:
    models: list[ModelSpec] = []
    scores: dict[str, dict[str, float | None]] = {}
    for spec in model_specs or MODEL_SPECS:
        result = load_model_result(eval_dir, spec)
        if result is None:
            continue
        invalid_tasks = set(result.get("tasks", {})) - set(TASK_KEYS)
        if invalid_tasks:
            raise ValueError(f"Unknown task IDs in {spec.file_name}: {sorted(invalid_tasks)}")
        models.append(spec)
        task_scores: dict[str, float | None] = {}
        for task in TASKS:
            task_result = result.get("tasks", {}).get(task.key, {})
            task_scores[task.key] = task.value_fn(task_result.get("metrics", {})) if task_result else None
        scores[spec.key] = task_scores
    return models, scores


def finite_values(values: list[float | None]) -> np.ndarray:
    return np.array(
        [float(value) for value in values if value is not None and math.isfinite(value)],
        dtype=float,
    )


def set_axis_limits(ax: plt.Axes, task: TaskSpec, values: list[float | None]) -> None:
    finite = finite_values(values)
    if finite.size == 0:
        return
    low = float(np.min(finite))
    high = float(np.max(finite))
    span = max(high - low, abs(high) * 0.08, 0.05)
    if task.direction == "high":
        ymin = min(0.0, low - span * 0.25)
        ymax = high + span * 0.35
    else:
        ymin = max(0.0, low - span * 0.35)
        ymax = high + span * 0.25
    if high <= 1.0 and low >= -0.25 and task.metric_label != "MAE":
        ymax = min(1.05, max(ymax, high + 0.05))
    ax.set_ylim(ymin, ymax)


def annotate_best(ax: plt.Axes, bars: list[Any], values: list[float | None], task: TaskSpec) -> None:
    finite = [(index, float(value)) for index, value in enumerate(values) if value is not None and math.isfinite(value)]
    if not finite:
        return
    best_value = max(value for _, value in finite) if task.direction == "high" else min(value for _, value in finite)
    y0, y1 = ax.get_ylim()
    offset = (y1 - y0) * 0.025
    for best_index, value in finite:
        if not math.isclose(value, best_value, rel_tol=1e-9, abs_tol=1e-9):
            continue
        bar = bars[best_index]
        bar.set_edgecolor("#111111")
        bar.set_linewidth(1.8)
        if task.direction == "high":
            y = bar.get_height() + offset
            va = "bottom"
        else:
            y = bar.get_height() - offset
            va = "top"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            "*",
            ha="center",
            va=va,
            fontsize=13,
            fontweight="bold",
        )


def plot_task_panel(
    output_dir: Path,
    models: list[ModelSpec],
    scores: dict[str, dict[str, float | None]],
    model_colors: dict[str, str] | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 4, figsize=(23, 14), constrained_layout=False)
    axes_flat = axes.flatten()
    x = np.arange(len(models))
    labels = [model.label for model in models]
    palette = model_colors or MODEL_COLORS
    colors = [palette.get(model.key, "#999999") for model in models]

    for ax, task in zip(axes_flat, TASKS, strict=False):
        values = [scores[model.key].get(task.key) for model in models]
        heights = [float(value) if value is not None and math.isfinite(float(value)) else np.nan for value in values]
        bars = ax.bar(x, heights, color=colors, alpha=0.88, width=0.74)
        annotate_best(ax, list(bars), values, task)
        set_axis_limits(ax, task, values)
        ax.set_title(
            f"{task.label} ({task.metric_label}, {'higher' if task.direction == 'high' else 'lower'} better)",
            fontsize=15,
            pad=10,
        )
        ax.grid(axis="y", color="#d9dfe7", linewidth=0.7, alpha=0.85)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", labelrotation=48, labelsize=11)
        ax.tick_params(axis="y", labelsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, ha="right")
        for index, value in enumerate(values):
            if value is None or not math.isfinite(float(value)):
                ax.text(
                    index,
                    ax.get_ylim()[0],
                    "NA",
                    ha="center",
                    va="bottom",
                    fontsize=10,
                    color="#777777",
                )

    for ax in axes_flat[len(TASKS) :]:
        ax.axis("off")

    fig.suptitle(
        "Quality-targeted Evaluation: Primary Metric by Task",
        fontsize=26,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.955,
        "Star marks the best model in each task. Values use each task's native metric scale.",
        ha="center",
        fontsize=14,
        color="#555555",
    )
    fig.subplots_adjust(left=0.045, right=0.99, top=0.92, bottom=0.08, wspace=0.22, hspace=0.48)
    out_path = output_dir / "quality_targeted_current_task_bars.png"
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    return out_path


def plot_win_count(
    output_dir: Path,
    models: list[ModelSpec],
    scores: dict[str, dict[str, float | None]],
    model_colors: dict[str, str] | None = None,
) -> Path:
    wins = {model.key: 0.0 for model in models}
    for task in TASKS:
        candidates: list[tuple[str, float]] = []
        for model in models:
            value = scores[model.key].get(task.key)
            if value is not None and math.isfinite(float(value)):
                candidates.append((model.key, float(value)))
        if not candidates:
            continue
        best_value = (
            max(value for _, value in candidates) if task.direction == "high" else min(value for _, value in candidates)
        )
        winners = [
            model_key for model_key, value in candidates if math.isclose(value, best_value, rel_tol=1e-9, abs_tol=1e-9)
        ]
        if winners:
            share = 1.0 / len(winners)
            for model_key in winners:
                wins[model_key] += share

    labels = [model.label for model in models]
    values = [wins[model.key] for model in models]
    palette = model_colors or MODEL_COLORS
    colors = [palette.get(model.key, "#999999") for model in models]
    fig, ax = plt.subplots(figsize=(13, 5.6))
    bars = ax.bar(np.arange(len(models)), values, color=colors, alpha=0.88, width=0.72)
    ax.set_ylim(0, max(values + [1]) + 1)
    ax.set_ylabel("Task win share", fontsize=14)
    ax.set_title(
        "Quality-targeted Evaluation: Task Win Share",
        fontsize=22,
        fontweight="bold",
        pad=14,
    )
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(axis="y", color="#d9dfe7", linewidth=0.7, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, value in zip(bars, values, strict=True):
        label = str(int(value)) if float(value).is_integer() else f"{value:.1f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.08,
            label,
            ha="center",
            va="bottom",
            fontsize=13,
        )
    fig.tight_layout()
    out_path = output_dir / "quality_targeted_current_win_count.png"
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    load_plot_dependencies()
    specs, colors = load_model_specs(args.models_config)
    models, scores = collect_scores(args.eval_dir, specs)
    if not models:
        raise SystemExit(f"No quality-targeted eval JSON files found under {args.eval_dir}")
    task_panel = plot_task_panel(args.output_dir, models, scores, colors)
    win_count = plot_win_count(args.output_dir, models, scores, colors)
    print(task_panel)
    print(win_count)
    print("models:", ", ".join(model.label for model in models))


if __name__ == "__main__":
    main()
