from __future__ import annotations

import argparse
import colorsys
import csv
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clinmaia.analysis.plot_echarts_radar import (
    CATEGORY_LABELS,
    CATEGORY_ORDER,
    academic_normalize,
    category_from_owner,
    compact_text,
    format_task_no,
    lower_is_better,
    safe_float,
    short_metric_name,
    short_task_name,
)
from clinmaia.config import find_repository_root as find_repo_root

np: Any
plt: Any
load_workbook: Any


def load_plot_dependencies() -> None:
    """Import plotting/Excel dependencies only when a figure is actually generated."""
    global np, plt, load_workbook
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot
    import numpy as numpy_module
    from openpyxl import load_workbook as openpyxl_load_workbook

    np = numpy_module
    plt = pyplot
    load_workbook = openpyxl_load_workbook


ROOT = find_repo_root(Path(__file__))

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

DEFAULT_EXCEL = ROOT / "outputs/reports/workbooks/实验结果整理.xlsx"
DEFAULT_OUT_DIR = ROOT / "outputs" / "figures"
DEFAULT_MODELS = 4
DEFAULT_EXCLUDED_MODELS = (
    "ours Qwen3.5-4b lora",
    "Qwen3.5-9b lora",
    "ours Qwen3.5-9b lora",
)
RADAR_FLOOR = 0.5

MODEL_COLORS: dict[str, str] = {
    "ours": "#E64B5D",
    "Qwen2.5VL-7B": "#4C78E6",
    "InternVL3-8B": "#2DB27D",
    "Hulu-Med-4B": "#9B6FE8",
    "Qwen2.5V-32B": "#F39C35",
    "Lingshu-32B": "#6C7A89",
    "Lingshu-7B": "#7D8797",
    "Qwen3-4B": "#66A6D9",
    "Qwen3VL-4B": "#66A6D9",
    "Qwen3VL-8B": "#3F83BD",
    "Qwen3-30B": "#35A7A8",
    "Qwen3VL-30B": "#35A7A8",
    "Hulu-Med-14B": "#C97E3A",
    "Hulu-Med-32B": "#A05A2C",
    "Hulu-30A3": "#B66BE8",
    "InternVL3-9B": "#1C8B62",
    "Qwen3.5-4B": "#F39C35",
    "Qwen3.5-9B": "#C55A93",
}

CATEGORY_NAMES: dict[str, str] = CATEGORY_LABELS

CATEGORY_HUES: dict[str, float] = {
    "text": 0.08,
    "imaging": 0.58,
    "timeseries": 0.35,
    "genetics": 0.01,
}

MODEL_SHORT_NAMES: dict[str, str] = {
    "ours": "Ours",
    "Qwen2.5VL-7B": "Qwen2.5VL\n-7B",
    "Qwen2.5V-32B": "Qwen2.5V\n-32B",
    "InternVL3-8B": "InternVL3\n-8B",
    "Hulu-Med-4B": "Hulu-Med\n-4B",
    "Hulu-Med-7B": "Hulu-Med\n-7B",
    "Hulu-Med-14B": "Hulu-Med\n-14B",
    "Hulu-Med-32B": "Hulu-Med\n-32B",
    "Hulu-30A3": "Hulu\n-30A3",
    "Lingshu-32B": "LingShu\n-32B",
    "Lingshu-7B": "LingShu\n-7B",
    "Qwen3-4B": "Qwen3\n-4B",
    "Qwen3VL-4B": "Qwen3VL\n-4B",
    "Qwen3VL-8B": "Qwen3VL\n-8B",
    "Qwen3-30B": "Qwen3\n-30B",
    "Qwen3VL-30B": "Qwen3VL\n-30B",
    "Qwen3.5-4B": "Qwen3.5\n-4B",
    "Qwen3.5-9B": "Qwen3.5\n-9B",
    "InternVL3-9B": "InternVL3\n-9B",
}


# ---------------------------------------------------------------------------
# colour helpers
# ---------------------------------------------------------------------------


def color_for_model(model: str, index: int) -> str:
    if model in MODEL_COLORS:
        return MODEL_COLORS[model]
    palette = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("tab20b").colors)
    rgb = palette[index % len(palette)]
    return f"#{int(rgb[0] * 255):02x}{int(rgb[1] * 255):02x}{int(rgb[2] * 255):02x}"


def category_colors(category: str, n: int) -> list[str]:
    h = CATEGORY_HUES[category]
    colors: list[str] = []
    for i in range(n):
        s = 0.14 + i * 0.36 / max(n - 1, 1)
        v = 0.92 - i * 0.22 / max(n - 1, 1)
        rgb = colorsys.hsv_to_rgb(h, s, v)
        colors.append(f"#{int(rgb[0] * 255):02x}{int(rgb[1] * 255):02x}{int(rgb[2] * 255):02x}")
    return colors


def get_task_category(axis: dict[str, Any]) -> str:
    return category_from_owner(axis.get("owner", ""))


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot all-task result radar and per-metric bars.")
    parser.add_argument("--excel", type=Path, default=DEFAULT_EXCEL)
    parser.add_argument("--sheet", default="实验结果汇总")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--top-k", type=int, default=DEFAULT_MODELS)
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional exact model list. Ours is added if present in the workbook.",
    )
    parser.add_argument(
        "--exclude-models",
        nargs="*",
        default=list(DEFAULT_EXCLUDED_MODELS),
        help="Exact workbook model names to ignore when plotting.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# excel reading
# ---------------------------------------------------------------------------


def clean_axis_label(task_no: Any, task_name: str, metric_name: str) -> str:
    label = f"T{format_task_no(task_no)} {short_task_name(task_name)}"
    metric_label = short_metric_name(metric_name)
    if metric_label:
        label = f"{label}\n{metric_label}"
    return label


def task8_axis_selector(axes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """For split task-8 result columns, keep the metric with the most runs."""
    task8_axes = [axis for axis in axes if str(axis.get("task_no")) == "8"]
    if len(task8_axes) <= 1:
        return axes
    selected = max(task8_axes, key=lambda axis: axis.get("valid_count", 0))
    return [axis for axis in axes if str(axis.get("task_no")) != "8" or axis is selected]


def read_workbook_axes(path: Path, sheet: str) -> tuple[list[dict[str, Any]], list[str]]:
    workbook = load_workbook(path, data_only=True)
    ws = workbook[sheet]

    model_rows: list[tuple[int, str]] = []
    for row_idx in range(5, ws.max_row + 1):
        model = compact_text(ws.cell(row_idx, 1).value)
        if not model:
            break
        model_rows.append((row_idx, model))

    axes: list[dict[str, Any]] = []
    current_owner = ""
    current_task_no: Any = None
    current_task_name = ""
    for col_idx in range(2, ws.max_column + 1):
        owner = compact_text(ws.cell(1, col_idx).value)
        task_name = compact_text(ws.cell(3, col_idx).value)
        metric_name = compact_text(ws.cell(4, col_idx).value)
        task_no = ws.cell(2, col_idx).value

        if task_name in {"Obs-Score", "Scored samples"}:
            break
        if owner:
            current_owner = owner
        if task_name:
            current_task_name = task_name
        if task_no not in (None, ""):
            current_task_no = task_no

        raw_values = {model: safe_float(ws.cell(row_idx, col_idx).value) for row_idx, model in model_rows}
        if not any(math.isfinite(value) for value in raw_values.values()):
            continue

        current_task_no_text = str(current_task_no)
        is_task8_continuation = current_task_no_text == "8"
        if not task_name and "基因" not in current_task_name and not is_task8_continuation:
            continue

        axis_no = current_task_no if current_task_no not in (None, "") else len(axes) + 1
        axes.append(
            {
                "label": clean_axis_label(axis_no, current_task_name, metric_name),
                "task_no": axis_no,
                "owner": current_owner,
                "task_name": current_task_name,
                "metric_name": metric_name,
                "direction": "low" if lower_is_better(current_task_name, metric_name) else "high",
                "raw_values": raw_values,
                "valid_count": sum(math.isfinite(value) for value in raw_values.values()),
                "column_index": col_idx,
            }
        )

    axes = task8_axis_selector(axes)
    models = [model for _, model in model_rows]
    return axes, models


# ---------------------------------------------------------------------------
# normalization & model selection
# ---------------------------------------------------------------------------


def normalize_axes(axes: list[dict[str, Any]], models: list[str]) -> None:
    for axis in axes:
        raw_values = [axis["raw_values"].get(model, math.nan) for model in models]
        scores = academic_normalize(raw_values, axis["task_name"], axis["metric_name"])
        axis["scores"] = dict(zip(models, scores, strict=True))


def exclude_models_from_axes(
    axes: list[dict[str, Any]],
    models: list[str],
    excluded_models: list[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    excluded = set(excluded_models)
    if not excluded:
        return axes, models
    kept_models = [model for model in models if model not in excluded]
    for axis in axes:
        axis["raw_values"] = {model: value for model, value in axis["raw_values"].items() if model in kept_models}
    return axes, kept_models


def model_coverage(axes: list[dict[str, Any]], model: str) -> tuple[int, float, float]:
    valid_scores = [axis["scores"].get(model) for axis in axes if axis["scores"].get(model) is not None]
    count = len(valid_scores)
    mean = float(np.mean(valid_scores)) if valid_scores else 0.0
    coverage = count / len(axes) if axes else 0.0
    return count, coverage, mean


def select_models(
    axes: list[dict[str, Any]],
    models: list[str],
    requested: list[str] | None,
    top_k: int,
) -> list[str]:
    available = set(models)
    if requested:
        selected = [model for model in requested if model in available]
        ours_count, _, _ = model_coverage(axes, "ours") if "ours" in available else (0, 0.0, 0.0)
        if ours_count > 0 and "ours" not in selected:
            selected.insert(0, "ours")
        return selected

    ranked = sorted(models, key=lambda model: model_coverage(axes, model), reverse=True)
    selected: list[str] = []
    ours_count, _, _ = model_coverage(axes, "ours") if "ours" in available else (0, 0.0, 0.0)
    if ours_count > 0:
        selected.append("ours")
    for model in ranked:
        if model == "ours":
            continue
        selected.append(model)
        if len(selected) >= top_k:
            break
    return selected


def task_sort_key(axis: dict[str, Any]) -> tuple[float, int]:
    task_no = axis.get("task_no")
    try:
        numeric_task_no = math.inf if task_no is None else float(task_no)
    except (TypeError, ValueError):
        numeric_task_no = math.inf
    return numeric_task_no, int(axis.get("column_index", 9999))


def category_sort_key(axis: dict[str, Any]) -> tuple[int, float, int]:
    cat_order = {category: index for index, category in enumerate(CATEGORY_ORDER)}
    task_no, column_index = task_sort_key(axis)
    return cat_order.get(get_task_category(axis), 9), task_no, column_index


def value_for(axis: dict[str, Any], model: str, normalized: bool) -> float:
    if normalized:
        value = axis["scores"].get(model)
        return math.nan if value is None else float(value)
    return float(axis["raw_values"].get(model, math.nan))


# ---------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------


def format_axis_value(value: float) -> str:
    if not math.isfinite(value):
        return ""
    abs_value = abs(value)
    if abs_value >= 100:
        return f"{value:.0f}"
    if abs_value >= 10:
        return f"{value:.1f}"
    if abs_value >= 1:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.3f}".rstrip("0").rstrip(".")


def formatted_value(value: float) -> str:
    if not math.isfinite(value):
        return "-"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.3f}".rstrip("0").rstrip(".")


def display_metric(axis: dict[str, Any]) -> str:
    metric = short_metric_name(str(axis.get("metric_name", "")))
    if metric:
        return metric
    task_name = str(axis.get("task_name", ""))
    if "营养" in task_name:
        return "MAE"
    if "胎盘" in task_name:
        return "Acc"
    return "Metric"


# ---------------------------------------------------------------------------
# radar chart
# ---------------------------------------------------------------------------


def _radar_direction_values(valid_values: list[float], direction: str) -> tuple[float, float]:
    """Return (best, worst) for the given direction."""
    if direction == "low":
        return min(valid_values), max(valid_values)
    return max(valid_values), min(valid_values)


def normalize_for_radar_axis(axis: dict[str, Any], models: list[str]) -> dict[str, float | None]:
    raw_values = {model: value_for(axis, model, normalized=False) for model in models}
    valid_values = [value for value in raw_values.values() if math.isfinite(value)]
    if not valid_values:
        axis["radar_best_value"] = math.nan
        return dict.fromkeys(models)

    best, worst = _radar_direction_values(valid_values, axis["direction"])
    axis["radar_best_value"] = best
    denominator = worst - best
    if math.isclose(denominator, 0.0):
        return {model: (1.0 if math.isfinite(value) else None) for model, value in raw_values.items()}

    return {
        model: (RADAR_FLOOR + ((worst - value) / denominator) * (1.0 - RADAR_FLOOR)) if math.isfinite(value) else None
        for model, value in raw_values.items()
    }


def _fill_missing(values: np.ndarray) -> np.ndarray:
    valid = np.isfinite(values)
    if valid.all() or not valid.any():
        return values
    if valid.sum() == 1:
        return np.full_like(values, float(values[valid][0]))
    idx = np.arange(len(values))
    valid_idx = idx[valid]
    valid_vals = values[valid]
    extended_idx = np.concatenate([valid_idx - len(values), valid_idx, valid_idx + len(values)])
    extended_vals = np.concatenate([valid_vals, valid_vals, valid_vals])
    return np.interp(idx, extended_idx, extended_vals)


def _angle_alignment(angle: float) -> tuple[str, str]:
    """Return (ha, va) for a label at the given polar angle (radians)."""
    x = math.cos(np.pi / 2 - angle)
    y = math.sin(np.pi / 2 - angle)
    ha = "left" if x > 0.25 else "right" if x < -0.25 else "center"
    va = "top" if y > 0.5 else "bottom" if y < -0.5 else "center"
    return ha, va


def _radial_label_style(angle: float) -> tuple[float, str]:
    """Return text rotation and horizontal anchor so the baseline is radial."""
    display_angle = 90.0 - math.degrees(angle)
    x = math.cos(np.pi / 2 - angle)
    if x < -0.05:
        return display_angle + 180.0, "right"
    return display_angle, "left"


def radar_label(axis: dict[str, Any]) -> str:
    label = str(axis["label"]).replace("\n", " ")
    if axis["direction"] != "low":
        return label
    metric = display_metric(axis)
    task = label.split(" ", 2)[:2]
    return f"{' '.join(task)} {metric}↓"


def plot_radar(
    axes: list[dict[str, Any]],
    models: list[str],
    out_dir: Path,
    output_stem: str = "all_tasks_overall_radar",
    title: str = "All-task Performance Radar",
) -> None:
    if "ours" in models:
        axes = [axis for axis in axes if axis["scores"].get("ours") is not None]
    for axis in axes:
        axis["radar_scores"] = normalize_for_radar_axis(axis, models)

    n_axes = len(axes)
    angles = np.linspace(0, 2 * np.pi, n_axes, endpoint=False)
    closed_angles = np.concatenate([angles, angles[:1]])

    wide_layout = n_axes >= 24
    fig = plt.figure(figsize=(24, 16) if wide_layout else (18, 18), facecolor="white")
    ax = fig.add_subplot(111, projection="polar")
    if wide_layout:
        ax.set_position([0.29, 0.20, 0.42, 0.58])
        value_radius = 1.07
        label_radius = 1.185
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    boundary_radius = 1.045 if wide_layout else 1.0
    ax.set_ylim(0, 1.26 if wide_layout else 1.12)
    if not wide_layout:
        ax.set_position([0.12, 0.18, 0.76, 0.66])
        value_radius = 1.025
        label_radius = 1.105
    ax.set_yticks([RADAR_FLOOR, (RADAR_FLOOR + 1.0) / 2, 1.0])
    ax.set_yticklabels(["", "", ""])
    ax.set_xticks(angles)
    ax.set_xticklabels([])
    ax.grid(False)
    ax.yaxis.grid(True, color="#d9dee7", linewidth=0.8, alpha=0.8)
    ax.xaxis.grid(False)
    if wide_layout:
        ax.spines["polar"].set_visible(False)
    else:
        ax.spines["polar"].set_color("#cfd6df")
        ax.spines["polar"].set_linewidth(1.0)
    boundary_angles: np.ndarray | None = None
    if wide_layout:
        boundary_angles = np.linspace(0, 2 * np.pi, 720)
        for angle in angles:
            ax.plot(
                [angle, angle],
                [0.0, boundary_radius],
                color="#d9dee7",
                linewidth=0.8,
                alpha=0.8,
                zorder=0,
            )

    for model_idx, model in enumerate(models):
        values = np.array(
            [
                math.nan if axis["radar_scores"].get(model) is None else float(axis["radar_scores"][model])
                for axis in axes
            ],
            dtype=float,
        )
        fill_values = _fill_missing(values)
        closed_fill = np.concatenate([fill_values, fill_values[:1]])
        color = color_for_model(model, model_idx)
        ax.fill(closed_angles, closed_fill, color=color, alpha=0.15, linewidth=0)
        ax.plot(closed_angles, closed_fill, color=color, linewidth=2.8, label=model)

    if boundary_angles is not None:
        ax.plot(
            boundary_angles,
            np.full_like(boundary_angles, boundary_radius),
            color="#9aa4b2",
            linewidth=1.35,
            zorder=5,
        )

    for angle, axis_data in zip(angles, axes, strict=True):
        ha, va = _angle_alignment(angle)
        ax.text(
            angle,
            value_radius,
            format_axis_value(float(axis_data.get("radar_best_value", math.nan))),
            ha=ha,
            va=va,
            fontsize=11.0,
            color="#7a828c",
        )
        rotation, radial_ha = _radial_label_style(angle)
        ax.text(
            angle,
            label_radius,
            radar_label(axis_data),
            ha=radial_ha,
            va="center",
            fontsize=12.3,
            color="#1f2328",
            rotation=rotation,
            rotation_mode="anchor",
        )

    if wide_layout:
        handles, labels = ax.get_legend_handles_labels()
        fig.suptitle(title, fontsize=30, fontweight="bold", y=0.965)
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.055),
            ncol=3,
            frameon=False,
            fontsize=16,
            handlelength=2.8,
        )
    else:
        handles, labels = ax.get_legend_handles_labels()
        fig.suptitle(title, fontsize=30, fontweight="bold", y=0.985)
        ax.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=3,
            frameon=False,
            fontsize=16,
            handlelength=2.8,
        )
    save_kwargs: dict[str, Any] = {} if wide_layout else {"bbox_inches": "tight"}
    fig.savefig(out_dir / f"{output_stem}.png", dpi=240, **save_kwargs)
    plt.close(fig)


# ---------------------------------------------------------------------------
# bar charts
# ---------------------------------------------------------------------------


@dataclass
class BarStyle:
    """Configuration for a bar-chart colouring / labelling strategy."""

    color_fn: Callable[[Any, list[str], dict[str, str]], list[str]]
    show_xtick_labels: bool
    show_category_in_title: bool
    legend_kind: str  # "model" | "category"


def _model_colors_fn(axis: Any, plotted_models: list[str], model_color_map: dict[str, str]) -> list[str]:
    return [model_color_map[model] for model in plotted_models]


def _category_colors_fn(axis: Any, plotted_models: list[str], _map: dict[str, str]) -> list[str]:
    return category_colors(get_task_category(axis), len(plotted_models))


MODEL_STYLE = BarStyle(
    color_fn=_model_colors_fn,
    show_xtick_labels=False,
    show_category_in_title=False,
    legend_kind="model",
)

CATEGORY_STYLE = BarStyle(
    color_fn=_category_colors_fn,
    show_xtick_labels=True,
    show_category_in_title=True,
    legend_kind="category",
)


def _group_axes_with_breaks(axes: list[dict[str, Any]], n_cols: int) -> list[dict[str, Any] | None]:
    """Group axes by category, inserting None paddings to force row breaks."""
    grouped: dict[str, list[dict[str, Any]]] = {cat: [] for cat in CATEGORY_ORDER}
    for axis in axes:
        cat = get_task_category(axis)
        grouped.setdefault(cat, []).append(axis)

    sequence: list[dict[str, Any] | None] = []
    for cat in CATEGORY_ORDER:
        batch = grouped.get(cat, [])
        if not batch:
            continue
        pos = len(sequence)
        if pos % n_cols != 0:
            sequence.extend([None] * (n_cols - pos % n_cols))
        sequence.extend(batch)
    return sequence


def _set_bar_ylim(ax: Any, finite_values: np.ndarray) -> None:
    lo = float(np.nanmin(finite_values))
    hi = max(0.0, float(np.nanmax(finite_values)))
    data_range = hi - lo
    if not math.isclose(data_range, 0.0):
        ax.set_ylim(lo - data_range * 0.15, hi + data_range * 0.18)
    else:
        pad = max(abs(hi), 1.0) * 0.18
        ax.set_ylim(lo - pad, hi + pad)


def _draw_bar_subplot(
    ax: Any,
    axis: dict[str, Any],
    plotted_models: list[str],
    plotted_values: np.ndarray,
    style: BarStyle,
    model_color_map: dict[str, str],
    many_models: bool,
) -> None:
    category = get_task_category(axis)
    plotted_colors = style.color_fn(axis, plotted_models, model_color_map)

    x = np.arange(len(plotted_models))
    bars = ax.bar(x, plotted_values, color=plotted_colors, width=0.72, alpha=0.92)

    finite_values = plotted_values[np.isfinite(plotted_values)]
    best_idx: int | None = None
    if finite_values.size:
        best_idx = int(np.nanargmin(plotted_values) if axis["direction"] == "low" else np.nanargmax(plotted_values))

    show_all_values = len(plotted_models) <= 12
    fontsize = 9.2 if many_models else 10.0
    for i, (bar, value) in enumerate(zip(bars, plotted_values, strict=True)):
        if show_all_values or plotted_models[i] == "ours" or i == best_idx:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                formatted_value(value),
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=fontsize,
                color="#333333",
            )

    if finite_values.size:
        _set_bar_ylim(ax, finite_values)

    ax.axhline(0, color="#d0d7de", linewidth=0.8)

    if style.show_xtick_labels:
        ax.set_xticks(x)
        ax.set_xticklabels(
            [MODEL_SHORT_NAMES.get(model, model) for model in plotted_models],
            fontsize=9.0 if many_models else 10.0,
            color="#444444",
        )
        ax.tick_params(axis="x", pad=0.5)
    else:
        ax.set_xticks([])

    direction = "lower better" if axis["direction"] == "low" else "higher better"
    metric = display_metric(axis)
    task_label = axis["label"].replace(chr(10), " ")
    if style.show_category_in_title:
        cat_name = CATEGORY_NAMES.get(category, category)
        title = f"{task_label}  [{cat_name}]\nMetric: {metric} | {direction}"
    else:
        title = f"{task_label}\nMetric: {metric} | {direction}"
    ax.set_title(title, fontsize=14.5 if many_models else 14.0, pad=10)
    ax.set_ylabel(metric, fontsize=12.0, color="#57606a")
    ax.tick_params(axis="y", labelsize=11.0)
    ax.grid(axis="y", color="#e6eaf0", linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#d0d7de")
    ax.spines["bottom"].set_color("#d0d7de")


def _add_bar_legend(fig: Any, models: list[str], style: BarStyle) -> None:
    if style.legend_kind == "model":
        handles = [
            plt.Rectangle((0, 0), 1, 1, color=color_for_model(model, idx), label=model)
            for idx, model in enumerate(models)
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=min(len(models), 8),
            frameon=False,
            fontsize=13.0 if len(models) > 12 else 16.0,
            bbox_to_anchor=(0.5, 0.995),
        )
    else:
        handles = [
            plt.Rectangle(
                (0, 0),
                1,
                1,
                color=category_colors(cat, 3)[1],
                label=CATEGORY_NAMES[cat],
            )
            for cat in CATEGORY_ORDER
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=4,
            frameon=False,
            fontsize=14,
            bbox_to_anchor=(0.5, 0.995),
        )


def plot_bars(
    axes: list[dict[str, Any]],
    models: list[str],
    out_dir: Path,
    output_stem: str,
    style: BarStyle = CATEGORY_STYLE,
) -> None:
    many_models = len(models) > 12
    n_cols = 3 if many_models else 5
    plot_sequence = _group_axes_with_breaks(axes, n_cols)

    n_rows = math.ceil(len(plot_sequence) / n_cols)
    fig_width = 30 if many_models else 24
    fig_height = (4.15 if many_models else 4.5) * n_rows
    fig, subplots = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height), facecolor="white")
    axs = np.array(subplots).reshape(-1)

    model_color_map = {model: color_for_model(model, idx) for idx, model in enumerate(models)}

    for idx, item in enumerate(plot_sequence):
        ax = axs[idx]
        if item is None:
            ax.axis("off")
            continue
        raw_values = np.array([value_for(item, model, normalized=False) for model in models], dtype=float)
        valid = np.flatnonzero(np.isfinite(raw_values))
        plotted_models = [models[int(i)] for i in valid]
        plotted_values = raw_values[valid]
        _draw_bar_subplot(
            ax,
            item,
            plotted_models,
            plotted_values,
            style,
            model_color_map,
            many_models,
        )

    for idx in range(len(plot_sequence), len(axs)):
        axs[idx].axis("off")

    _add_bar_legend(fig, models, style)
    fig.suptitle("Per-task / Per-metric Raw Results", fontsize=30, fontweight="bold", y=1.02)
    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.955), h_pad=2.8, w_pad=1.8)
    fig.savefig(out_dir / f"{output_stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# csv export
# ---------------------------------------------------------------------------


def write_results_csv(axes: list[dict[str, Any]], models: list[str], out_dir: Path, filename: str) -> None:
    path = out_dir / filename
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["axis", "owner", "task_name", "metric_name", "direction", *models])
        for axis in axes:
            writer.writerow(
                [
                    axis["label"].replace("\n", " "),
                    axis.get("owner", ""),
                    axis["task_name"],
                    axis["metric_name"],
                    axis["direction"],
                    *[formatted_value(value_for(axis, model, normalized=False)) for model in models],
                ]
            )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    load_plot_dependencies()
    axes, all_models = read_workbook_axes(args.excel, args.sheet)
    axes, all_models = exclude_models_from_axes(axes, all_models, args.exclude_models)
    normalize_axes(axes, all_models)

    axes_by_task = sorted(axes, key=task_sort_key)
    axes_by_category = sorted(axes, key=category_sort_key)

    selected_models = select_models(axes_by_task, all_models, args.models, args.top_k)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_radar(axes_by_task, selected_models, args.output_dir)
    axes_no_genetics = [axis for axis in axes_by_task if get_task_category(axis) != "genetics"]
    if axes_no_genetics:
        plot_radar(
            axes_no_genetics,
            all_models,
            args.output_dir,
            output_stem="all_tasks_overall_radar_no_genetics_all_models",
            title="All-task Performance Radar (No Genetics)",
        )
    plot_bars(
        axes_by_category,
        all_models,
        args.output_dir,
        "all_tasks_per_metric_bars_all_models",
        style=MODEL_STYLE,
    )
    plot_bars(
        axes_by_category,
        all_models,
        args.output_dir,
        "all_tasks_per_metric_bars_by_category",
        style=CATEGORY_STYLE,
    )

    # per-modality radars by owner row in the workbook.
    for cat_key in CATEGORY_ORDER:
        cat_axes = [a for a in axes_by_task if get_task_category(a) == cat_key]
        if not cat_axes:
            continue
        cat_models = select_models(cat_axes, all_models, args.models, top_k=6)
        cat_name = CATEGORY_NAMES[cat_key]
        print(f"\n[{cat_name}] {len(cat_axes)} axes")
        for model in cat_models:
            count, coverage, mean = model_coverage(cat_axes, model)
            print(f"  {model}: {count}/{len(cat_axes)} ({coverage:.1%}), normalized_mean={mean:.4f}")
        plot_radar(
            cat_axes,
            cat_models,
            args.output_dir,
            output_stem=f"all_tasks_overall_radar_{cat_key}",
            title=f"{cat_name} Performance Radar",
        )
    write_results_csv(
        axes_by_category,
        all_models,
        args.output_dir,
        "all_tasks_all_models_results_for_bars.csv",
    )
    write_results_csv(
        axes_by_task,
        selected_models,
        args.output_dir,
        "all_tasks_selected_results_for_plots.csv",
    )

    print(f"Axes: {len(axes_by_task)}")
    print("Models:")
    for model in selected_models:
        count, coverage, mean = model_coverage(axes_by_task, model)
        print(f"  {model}: {count}/{len(axes_by_task)} ({coverage:.1%}), normalized_mean={mean:.4f}")
    print(args.output_dir / "all_tasks_overall_radar.png")
    print(args.output_dir / "all_tasks_overall_radar_no_genetics_all_models.png")
    print(args.output_dir / "all_tasks_per_metric_bars_all_models.png")


if __name__ == "__main__":
    main()
