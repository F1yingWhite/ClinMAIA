from __future__ import annotations

import argparse
import csv
import json
import math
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
DEFAULT_METRIC_CSV = ROOT / "outputs" / "eval" / "base_model_one_metric_per_task.csv"
DEFAULT_PARSE_CSV = ROOT / "outputs" / "eval" / "base_model_parse_summary.csv"
DEFAULT_OUT_DIR = ROOT / "outputs" / "figures"
COVERAGE_THRESHOLD = 0.8
MIN_VALID_SCORE = 0.2

TASK_LABELS = {
    "M1-04": "M1-04 BP",
    "M1-02": "M1-02 Insulin",
    "M3-02": "M3-02 Growth",
    "M3-03": "M3-03 UA Flow",
    "M4-03": "M4-03 CTG",
    "M4-04": "M4-04 Acidosis",
    "M4-01": "M4-01 Delivery",
    "M4-07": "M4-07 Bleeding",
    "M5-01": "M5-01 Apgar",
    "M5-02": "M5-02 Asphyxia",
    "M5-04": "M5-04 Bilirubin",
}

TASK_METRIC_LABELS = {
    "M1-04": "Avg R2",
    "M1-02": "F1",
    "M3-02": "Avg R2",
    "M3-03": "Avg R2",
    "M4-03": "Macro-F1",
    "M4-04": "pH MAE",
    "M4-01": "Macro-F1",
    "M4-07": "Bleeding MAE",
    "M5-01": "Apgar MAE",
    "M5-02": "Macro-F1",
    "M5-04": "Bilirubin MAE",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot non-finetuned base-model ability figures.")
    parser.add_argument("--metric-csv", type=Path, default=DEFAULT_METRIC_CSV)
    parser.add_argument("--parse-csv", type=Path, default=DEFAULT_PARSE_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--coverage-threshold", type=float, default=COVERAGE_THRESHOLD)
    return parser.parse_args(argv)


def safe_float(value: str | None) -> float:
    if value is None:
        return math.nan
    text = str(value).strip()
    if not text or text == "-":
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def read_metric_table(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty metric CSV: {path}")
        model_names = [name for name in reader.fieldnames[4:] if name != "best"]
        rows: list[dict[str, Any]] = []
        for row in reader:
            task_key = row["task"]
            if task_key not in TASK_KEYS:
                raise ValueError(f"Unknown task ID in {path}: {task_key!r}")
            rows.append(
                {
                    "task": task_key,
                    "label": TASK_LABELS[task_key],
                    "metric": row["metric"],
                    "direction": (
                        "low"
                        if any(token in str(row["direction"]).lower() for token in ("low", "↓", "低"))
                        else "high"
                    ),
                    "values": {model: safe_float(row.get(model)) for model in model_names},
                }
            )
    rows.sort(key=lambda item: TASK_KEYS.index(item["task"]))
    return rows, model_names


def read_coverages(parse_csv: Path, model_names: list[str]) -> dict[str, dict[str, float]]:
    coverages = {model: dict.fromkeys(TASK_KEYS, 1.0) for model in model_names}
    if not parse_csv.exists():
        return coverages

    with parse_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            model = row.get("model", "")
            result_file = row.get("result_file", "").strip("`")
            if model not in coverages or not result_file:
                continue
            path = ROOT / result_file if not result_file.startswith("/") else Path(result_file)
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as jf:
                data = json.load(jf)
            model_result: dict[str, Any] = next(iter(data.get("model_results", {}).values()), {})
            for task_key, task_data in model_result.get("tasks", {}).items():
                if task_key not in TASK_KEYS:
                    raise ValueError(f"Unknown task ID in {path}: {task_key!r}")
                requested = float(task_data.get("requested_samples") or 0)
                successful = float(task_data.get("successful_samples") or 0)
                coverages[model][task_key] = successful / requested if requested > 0 else 0.0
    return coverages


def normalize_task(values: list[float], direction: str, coverage: list[float], threshold: float) -> list[float]:
    arr = np.array(values, dtype=float)
    coverage_arr = np.array(coverage, dtype=float)
    valid = np.isfinite(arr) & (coverage_arr >= threshold)
    if not valid.any():
        return [math.nan] * len(values)

    lo = float(np.nanmin(np.where(valid, arr, np.nan)))
    hi = float(np.nanmax(np.where(valid, arr, np.nan)))
    if math.isclose(lo, hi):
        score = np.where(valid, 1.0, np.nan)
    elif direction == "high":
        score = (arr - lo) / (hi - lo)
    else:
        score = (hi - arr) / (hi - lo)

    score = np.where(valid, MIN_VALID_SCORE + score * (1.0 - MIN_VALID_SCORE), np.nan)
    weighted = np.where(valid, score * coverage_arr, 0.0)
    return [float(x) if np.isfinite(x) else math.nan for x in weighted]


def metric_axis_label(row: dict[str, Any]) -> str:
    metric = TASK_METRIC_LABELS.get(str(row.get("task")), str(row["metric"]))
    if row["direction"] == "low":
        return f"{metric} ↓"
    return f"{metric} ↑"


def make_palette(model_names: list[str]) -> dict[str, str]:
    cmap = plt.get_cmap("tab20")
    return {model: cast(str, cmap(i % 20)) for i, model in enumerate(model_names)}


def write_tables(
    out_dir: Path,
    rows: list[dict[str, Any]],
    model_names: list[str],
    coverages: dict[str, dict[str, float]],
    score_matrix: np.ndarray,
    raw_score_matrix: np.ndarray,
    mean_scores: np.ndarray,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    selected_path = out_dir / "non_finetuned_selected_metrics.csv"
    with selected_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "metric", *model_names])
        for row in rows:
            writer.writerow([row["label"], metric_axis_label(row), *[row["values"][model] for model in model_names]])

    coverage_path = out_dir / "non_finetuned_metric_coverages.csv"
    with coverage_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", *[row["label"] for row in rows]])
        for model in model_names:
            writer.writerow([model, *[f"{coverages[model].get(row['task'], 0.0):.6f}" for row in rows]])

    raw_score_path = out_dir / "non_finetuned_raw_normalized_scores.csv"
    with raw_score_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", *[row["label"] for row in rows], "mean_score"])
        for model, row_scores in zip(model_names, raw_score_matrix, strict=True):
            writer.writerow(
                [model, *[f"{v:.6f}" if np.isfinite(v) else "" for v in row_scores], f"{np.nanmean(row_scores):.6f}"]
            )

    score_path = out_dir / "non_finetuned_ability_scores.csv"
    with score_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", *[row["label"] for row in rows], "mean_score"])
        for model, row_scores, mean_score in zip(model_names, score_matrix, mean_scores, strict=True):
            writer.writerow([model, *[f"{v:.6f}" if np.isfinite(v) else "" for v in row_scores], f"{mean_score:.6f}"])


def build_scores(
    rows: list[dict[str, Any]],
    model_names: list[str],
    coverages: dict[str, dict[str, float]],
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    weighted_scores = []
    raw_scores = []
    for row in rows:
        values = [row["values"][model] for model in model_names]
        coverage = [coverages[model].get(row["task"], 1.0) for model in model_names]
        weighted = normalize_task(values, row["direction"], coverage, threshold)
        raw = normalize_task(values, row["direction"], [1.0] * len(model_names), 0.0)
        weighted_scores.append(weighted)
        raw_scores.append(raw)
    score_matrix = np.array(weighted_scores, dtype=float).T
    raw_score_matrix = np.array(raw_scores, dtype=float).T
    mean_scores = np.nanmean(score_matrix, axis=1)
    return score_matrix, raw_score_matrix, mean_scores


def plot_radar(
    out_dir: Path,
    rows: list[dict[str, Any]],
    model_names: list[str],
    score_matrix: np.ndarray,
    mean_scores: np.ndarray,
    palette: dict[str, str],
) -> None:
    labels = [row["label"] for row in rows]
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    closed_angles = np.concatenate([angles, angles[:1]])
    top_models = set(np.array(model_names, dtype=object)[np.argsort(mean_scores)[-3:]])

    fig = plt.figure(figsize=(14.5, 11.5))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles), labels, fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=9, color="#666666")
    ax.spines["polar"].set_color("#B7B7B7")
    ax.spines["polar"].set_linewidth(1.1)
    ax.grid(color="#D0D0D0", linewidth=1.0)

    for model, row_scores in zip(model_names, score_matrix, strict=True):
        values = np.nan_to_num(row_scores, nan=0.0)
        closed_values = np.concatenate([values, values[:1]])
        highlighted = model in top_models
        ax.plot(
            closed_angles,
            closed_values,
            label=model,
            color=palette[model],
            linewidth=3.0 if highlighted else 1.6,
            alpha=0.92 if highlighted else 0.34,
        )
        if highlighted:
            ax.fill(closed_angles, closed_values, color=palette[model], alpha=0.08)

    ax.set_title("Base model ability radar", fontsize=24, fontweight="bold", pad=34)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.23),
        ncol=4,
        frameon=False,
        fontsize=10.5,
        handlelength=2.2,
        columnspacing=1.2,
    )
    fig.tight_layout(rect=(0.02, 0.08, 0.98, 0.96))
    fig.savefig(out_dir / "non_finetuned_ability_radar.png", bbox_inches="tight")
    plt.close(fig)


def format_bar_value(value: float, direction: str) -> str:
    if not math.isfinite(value):
        return "NA"
    if direction == "low" and value >= 10:
        return f"{value:.1f}"
    return f"{value:.3f}"


def plot_bars(
    out_dir: Path,
    rows: list[dict[str, Any]],
    model_names: list[str],
    mean_scores: np.ndarray,
    palette: dict[str, str],
) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(24, 18.5))
    flat_axes = list(np.ravel(axes))
    panels = rows + [
        {
            "label": "Overall",
            "metric": "Ability score",
            "direction": "high",
            "values": dict(zip(model_names, mean_scores, strict=True)),
        }
    ]
    letters = "abcdefghijklmnop"

    for idx, (ax, row) in enumerate(zip(flat_axes, panels, strict=False)):
        values = [float(row["values"].get(model, math.nan)) for model in model_names]
        arr = np.array(values, dtype=float)
        finite = np.isfinite(arr)
        plot_values = np.where(finite, arr, 0.0)
        x = np.arange(len(model_names))
        bars = ax.bar(
            x,
            plot_values,
            color=[palette[model] for model in model_names],
            edgecolor="#666666",
            linewidth=0.7,
            width=0.72,
        )
        for bar, ok in zip(bars, finite, strict=True):
            if not bool(ok):
                bar.set_alpha(0.20)
                bar.set_hatch("//")

        ax.set_title(str(row["label"]), fontsize=13, fontweight="bold", pad=8)
        ax.text(-0.11, 1.08, letters[idx], transform=ax.transAxes, fontsize=15, fontweight="bold")
        ax.set_ylabel(metric_axis_label(row) if row["label"] != "Overall" else "Ability score ↑", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=42, ha="right", fontsize=7.4)
        ax.grid(axis="y", color="#E8E8E8", linewidth=0.9)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#999999")
        ax.spines["bottom"].set_color("#999999")

        if row["direction"] == "high":
            lo = min(float(np.nanmin(arr)) if finite.any() else 0.0, 0.0)
            hi = max(float(np.nanmax(arr)) if finite.any() else 1.0, 0.1)
            ax.set_ylim(lo - 0.12 * (hi - lo), hi + 0.22 * (hi - lo))
            ax.axhline(0, color="#BDBDBD", linewidth=0.8)
        else:
            hi = float(np.nanmax(arr)) if finite.any() else 1.0
            ax.set_ylim(0, hi * 1.22 if hi > 0 else 1)

        ymin, ymax = ax.get_ylim()
        span = ymax - ymin
        for bar, value in zip(bars, values, strict=True):
            if not math.isfinite(value):
                continue
            height = float(bar.get_height())
            y = height + 0.018 * span if height >= 0 else height - 0.04 * span
            ax.text(
                float(bar.get_x() + bar.get_width() / 2),
                y,
                format_bar_value(value, str(row["direction"])),
                ha="center",
                va="bottom" if height >= 0 else "top",
                rotation=90,
                fontsize=6.2,
                color="#2F2F2F",
            )

    for ax in flat_axes[len(panels) :]:
        ax.axis("off")

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=palette[model], edgecolor="#666666", linewidth=0.8, label=model)
        for model in model_names
    ]
    fig.suptitle("Base model subtask-wise comparison", fontsize=24, fontweight="bold", y=0.987)
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, 0.012),
        columnspacing=1.25,
        handlelength=1.2,
    )
    fig.tight_layout(rect=(0.02, 0.065, 0.98, 0.955), h_pad=2.25, w_pad=1.8)
    fig.savefig(out_dir / "non_finetuned_ability_bar.png", bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    load_plot_dependencies()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows, model_names = read_metric_table(args.metric_csv)
    coverages = read_coverages(args.parse_csv, model_names)
    score_matrix, raw_score_matrix, mean_scores = build_scores(rows, model_names, coverages, args.coverage_threshold)
    palette = make_palette(model_names)

    write_tables(args.output_dir, rows, model_names, coverages, score_matrix, raw_score_matrix, mean_scores)
    plot_radar(args.output_dir, rows, model_names, score_matrix, mean_scores, palette)
    plot_bars(args.output_dir, rows, model_names, mean_scores, palette)

    print(args.output_dir / "non_finetuned_ability_radar.png")
    print(args.output_dir / "non_finetuned_ability_bar.png")


if __name__ == "__main__":
    main()
