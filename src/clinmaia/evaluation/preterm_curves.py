"""Plot frozen preterm metrics; exported plot.py also runs beside its data directory."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from PIL import Image

DEFAULT_REFERENCE_MODEL = "clinmaia"
MAIN = "full_fixed_test"
SENSITIVITY = "not_delivered_sensitivity"
WEEKS = tuple(range(25, 38))
AUROC_SOURCE_NAMES = (
    "continuous_main_auroc.csv",
    "continuous_not_delivered_sensitivity.csv",
    "model_catalog.csv",
)
AUROC_FIELDS = (
    "model",
    "cohort",
    "interval_start_week",
    "cutoff_exclusive_week",
    "parse_view",
    "n",
    "positive",
    "negative",
    "invalid_positive",
    "invalid_negative",
    "score_n",
    "score_positive",
    "score_negative",
    "missing_score",
    "roc_auc",
    "roc_auc_ci_low",
    "roc_auc_ci_high",
    "roc_auc_valid_bootstrap",
    "bootstrap_replicates",
)
SOURCE_FILES = (
    "overall_metrics.csv",
    "continuous_main_auroc.csv",
    "continuous_not_delivered_sensitivity.csv",
    "model_catalog.csv",
)
DEFAULT_ALL_METRICS_SOURCE = "source_all_metrics_1196.csv"
METRICS = (
    ("acc", "Accuracy"),
    ("f1", "F1 (positive class)"),
    ("recall", "Recall (positive class)"),
    ("pre", "Precision (positive class)"),
    ("macro_f1", "Macro-F1"),
    ("micro_f1", "Micro-F1"),
    ("weighted_f1", "Weighted F1"),
    ("roc_auc", "AUROC"),
    ("pr_ap", "Average precision (AP)"),
)
PALETTE = (
    "#1565C0",
    "#2E7D32",
    "#8E24AA",
    "#D17A00",
    "#00838F",
    "#5E35B1",
    "#795548",
    "#355C7D",
    "#6F8B19",
    "#C05C89",
    "#3D4048",
)
POINT_FIELDS = (
    "figure",
    "panel",
    "cohort",
    "parse_view",
    "model",
    "metric",
    "series_role",
    "cutoff_exclusive_week",
    "y",
    "ci_low",
    "ci_high",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def number(value: str) -> float:
    return float(value) if value else math.nan


def write_csv(path: Path, rows: list[dict], fields: tuple | list) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def short_name(display: str) -> str:
    return (
        display.replace("-Instruct", "")
        .replace("-HF", "")
        .replace("InternVL2_5", "InternVL2.5")
        .replace("medgemma", "MedGemma")
        .replace("-it", "")
        .replace("llava-med-v1.5-mistral-7b", "LLaVA-Med-v1.5-7B")
    )


def model_styles(catalog: list[dict[str, str]], *, reference_model: str) -> dict[str, dict]:
    styles = {}
    baseline_index = 0
    for row in catalog:
        model = row["model"]
        if model == reference_model:
            color, linestyle, linewidth = "#C62828", "-", 3.0
        else:
            color = PALETTE[baseline_index % len(PALETTE)]
            linestyle = "-" if baseline_index < len(PALETTE) else "--"
            linewidth = 1.15
            baseline_index += 1
        styles[model] = {
            "color": color,
            "linestyle": linestyle,
            "linewidth": linewidth,
            "label": short_name(row["display_name"]),
        }
    return styles


def table_index(rows: list[dict[str, str]], cohort: str) -> dict[tuple[str, int], dict]:
    selected = [row for row in rows if row["cohort"] == cohort]
    index = {}
    for row in selected:
        key = (row["model"], int(row["cutoff_exclusive_week"]))
        if key in index:
            raise ValueError(f"Duplicate aggregate row: {cohort}, {key}")
        index[key] = row
    return index


def check_sources(tables: dict, models: list[str]) -> dict:
    if not models or len(models) != len(set(models)):
        raise ValueError("The frozen catalog must contain unique models.")
    indexes = {
        "main": table_index(tables["continuous_main_auroc.csv"], MAIN),
        "sensitivity": table_index(tables["continuous_not_delivered_sensitivity.csv"], SENSITIVITY),
        "nine_main": table_index(tables["overall_metrics.csv"], MAIN),
        "nine_sensitivity": table_index(tables["overall_metrics.csv"], SENSITIVITY),
    }
    weeks = tuple(sorted({week for _, week in indexes["main"]}))
    if not weeks:
        raise ValueError("No cutoff weeks found in main AUROC table.")
    expected = {(model, week) for model in models for week in weeks}
    for name, index in indexes.items():
        if set(index) != expected:
            raise ValueError(f"Incomplete model/cutoff membership in {name}.")
    differences = {"macro_f1": 0.0, "roc_auc": 0.0}
    main_denominator: tuple[int, int, int] | None = None
    for ci_key, nine_key in (("main", "nine_main"), ("sensitivity", "nine_sensitivity")):
        ci_index, nine_index = indexes[ci_key], indexes[nine_key]
        for key in expected:
            row, original = ci_index[key], nine_index[key]
            if row["parse_view"] != "compatible":
                raise ValueError("Only the compatible parse view is allowed.")
            for field in ("n", "positive", "negative", "invalid_positive", "invalid_negative", "missing_score"):
                if row[field] != original[field]:
                    raise ValueError(f"Aggregate denominator mismatch: {key}, {field}")
            if row["score_n"] != original["score_rows"]:
                raise ValueError(f"Score coverage mismatch: {key}")
            n, positive, negative = (int(row[field]) for field in ("n", "positive", "negative"))
            if n != positive + negative or n != int(row["score_n"]) + int(row["missing_score"]):
                raise ValueError(f"Invalid aggregate denominator accounting: {key}")
            if ci_key == "main":
                if main_denominator is None:
                    main_denominator = (n, positive, negative)
                elif (n, positive, negative) != main_denominator:
                    raise ValueError(f"Unexpected fixed-test denominator: {key}")
            for metric in differences:
                a, b = number(row[metric]), number(original[metric])
                if math.isnan(a) != math.isnan(b):
                    raise ValueError(f"Missing-value mismatch: {key}, {metric}")
                if math.isfinite(a):
                    difference = abs(a - b)
                    differences[metric] = max(differences[metric], difference)
                    if difference > 1e-12:
                        raise ValueError(f"Material metric mismatch: {key}, {metric}")
    assert main_denominator is not None
    return {
        "indexes": indexes,
        "weeks": weeks,
        "main_denominator": main_denominator,
        "max_source_numeric_difference": differences,
    }


def check_auroc_sources(tables: dict, models: list[str]) -> dict:
    if not models or len(models) != len(set(models)):
        raise ValueError("The frozen catalog must contain unique models.")
    indexes = {
        "main": table_index(tables["continuous_main_auroc.csv"], MAIN),
        "sensitivity": table_index(tables["continuous_not_delivered_sensitivity.csv"], SENSITIVITY),
    }
    weeks = tuple(sorted({week for _, week in indexes["main"]}))
    if not weeks:
        raise ValueError("No cutoff weeks found in main AUROC table.")
    expected = {(model, week) for model in models for week in weeks}
    main_denominator: tuple[int, int, int] | None = None
    for name, index in indexes.items():
        if set(index) != expected:
            raise ValueError(f"Incomplete model/cutoff membership in {name}.")
        for key, row in index.items():
            if row["parse_view"] != "compatible":
                raise ValueError("Only the compatible parse view is allowed.")
            n, positive, negative = (int(row[field]) for field in ("n", "positive", "negative"))
            score_n, score_positive, score_negative = (
                int(row[field]) for field in ("score_n", "score_positive", "score_negative")
            )
            if n != positive + negative or n != score_n + int(row["missing_score"]):
                raise ValueError(f"Invalid aggregate denominator accounting: {key}")
            if score_n != score_positive + score_negative:
                raise ValueError(f"Invalid score subset accounting: {key}")
            if name == "main":
                if main_denominator is None:
                    main_denominator = (n, positive, negative)
                elif (n, positive, negative) != main_denominator:
                    raise ValueError(f"Unexpected fixed-test denominator: {key}")
            if bool(row["roc_auc"]) != (score_positive > 0 and score_negative > 0):
                raise ValueError(f"AUROC definition/score-subset mismatch: {key}")
    assert main_denominator is not None
    return {"indexes": indexes, "weeks": weeks, "main_denominator": main_denominator}


class Renderer:
    def __init__(
        self,
        out: Path,
        models: list[str],
        styles: dict,
        indexes: dict,
        *,
        reference_model: str,
        weeks: tuple[int, ...] = WEEKS,
        main_denominator: tuple[int, int, int] = (0, 0, 0),
        auroc_only: bool = False,
    ):
        self.out = out
        self.models = models
        self.styles = styles
        self.indexes = indexes
        self.reference_model = reference_model
        self.weeks = weeks
        self.main_denominator = main_denominator
        self.auroc_only = auroc_only
        self.points: list[dict] = []
        self.exports: list[dict] = []

    def axis(self, ax, title: str, *, small: bool = False) -> None:
        ax.set_title(title, loc="left", fontsize=11 if small else 15, fontweight="bold", pad=10)
        ax.set_xlim(min(self.weeks) - 0.3, max(self.weeks) + 0.3)
        ax.set_ylim(0, 1)
        ticks = self.weeks[::3] if small else self.weeks
        ax.set_xticks(ticks, [f"<{week}" for week in ticks])
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.tick_params(labelsize=8 if small else 10, length=3, color="#78808B")
        ax.grid(axis="y", color="#E4E8EE", linewidth=0.65)
        ax.grid(axis="x", color="#F0F2F5", linewidth=0.35)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#AEB5BF")
        ax.set_xlabel("Cutoff week b (history GA < b)", fontsize=8 if small else 11, labelpad=9)

    def curve(
        self,
        ax,
        figure: str,
        panel: str,
        cohort: str,
        model: str,
        metric: str,
        index: dict,
        *,
        ci: bool = False,
        panel_metric: bool = False,
    ) -> None:
        rows = [index[(model, week)] for week in self.weeks]
        ys = np.asarray([number(row[metric]) for row in rows], dtype=float)
        style = self.styles[model]
        is_reference = model == self.reference_model
        auc_in_panel = panel_metric and metric == "roc_auc" and not self.auroc_only
        (line,) = ax.plot(
            self.weeks,
            ys,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=(2.0 if is_reference else 1.8) if panel_metric else style["linewidth"],
            marker="D" if auc_in_panel else "o",
            markersize=3.1 if panel_metric else (4.2 if is_reference else 2.5),
            markerfacecolor="white" if auc_in_panel else style["color"],
            markeredgewidth=0.65,
            alpha=0.68 if auc_in_panel else (1.0 if is_reference else 0.79),
            zorder=20 if is_reference else 3,
            label=style["label"],
        )
        if ci:
            lows = np.asarray([number(row[f"{metric}_ci_low"]) for row in rows])
            highs = np.asarray([number(row[f"{metric}_ci_high"]) for row in rows])
            ax.fill_between(
                self.weeks,
                lows,
                highs,
                color=style["color"],
                alpha=0.075 if auc_in_panel else 0.14,
                linewidth=0,
                zorder=1,
                hatch="///" if auc_in_panel else None,
            )
        xdata, ydata = line.get_data()
        for offset, (x, y) in enumerate(zip(xdata, ydata, strict=True)):
            self.points.append(
                {
                    "figure": figure,
                    "panel": panel,
                    "cohort": cohort,
                    "parse_view": "compatible",
                    "model": model,
                    "metric": metric,
                    "series_role": "model",
                    "cutoff_exclusive_week": int(x),
                    "y": "" if not math.isfinite(y) else repr(float(y)),
                    "ci_low": rows[offset].get(f"{metric}_ci_low", "") if ci else "",
                    "ci_high": rows[offset].get(f"{metric}_ci_high", "") if ci else "",
                }
            )

    def all_models(self, ax, figure: str, panel: str, cohort: str, metric: str, index: dict) -> None:
        ordered = [model for model in self.models if model != self.reference_model]
        if self.reference_model in self.models:
            ordered.append(self.reference_model)
        for model in ordered:
            self.curve(ax, figure, panel, cohort, model, metric, index)

    def legend(self, fig, *, anchor: tuple = (0.5, 0.04), only_auroc: bool = False) -> None:
        handles = []
        labels = []
        for model in self.models:
            style = self.styles[model]
            label = style["label"]
            if model == "huatuogpt-v-34b":
                label += " [AUROC: NA]" if only_auroc else " [AUROC/AP: NA]"
            handles.append(
                Line2D(
                    [],
                    [],
                    color=style["color"],
                    linestyle=style["linestyle"],
                    linewidth=style["linewidth"],
                    marker="o",
                    markersize=3,
                )
            )
            labels.append(label)
        legend = fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=anchor,
            ncol=4,
            frameon=False,
            fontsize=10,
            handlelength=2.7,
            columnspacing=2.2,
            labelspacing=0.85,
            handletextpad=0.65,
        )
        for label, model in zip(legend.get_texts(), self.models, strict=True):
            if model == self.reference_model:
                label.set_color(self.styles[model]["color"])
                label.set_fontweight("bold")

    def save(self, fig, name: str, *, preview: bool = False) -> None:
        figure_dir = self.out / "figures"
        figure_dir.mkdir(parents=True, exist_ok=True)
        for extension in ("png", "pdf", "svg"):
            path = figure_dir / f"{name}.{extension}"
            fig.savefig(path, dpi=300, facecolor="white")
            exported = {"file": str(path.relative_to(self.out)), "format": extension, "bytes": path.stat().st_size}
            if extension == "png":
                with Image.open(path) as im:
                    exported["width_px"], exported["height_px"] = im.size
            self.exports.append(exported)
        if preview:
            path = figure_dir / f"{name}_preview.png"
            fig.savefig(path, dpi=200, facecolor="white")
            with Image.open(path) as im:
                width, height = im.size
            self.exports.append(
                {
                    "file": str(path.relative_to(self.out)),
                    "format": "png",
                    "bytes": path.stat().st_size,
                    "width_px": width,
                    "height_px": height,
                    "role": "chat_preview",
                }
            )
        plt.close(fig)

    def overview(self, *, sensitivity: bool = False) -> None:
        name = "sensitivity_overview" if sensitivity else "overview"
        cohort = SENSITIVITY if sensitivity else MAIN
        index = self.indexes["sensitivity" if sensitivity else "main"]
        fig, axes = plt.subplots(1, 2, figsize=(18, 9.2))
        fig.subplots_adjust(left=0.055, right=0.982, top=0.835, bottom=0.35, wspace=0.14)
        for ax, metric, title in zip(axes, ("macro_f1", "roc_auc"), ("A  Macro-F1", "B  AUROC"), strict=True):
            self.axis(ax, title)
            self.all_models(ax, name, metric, cohort, metric, index)
        axes[0].set_ylabel("Metric value", fontsize=11)
        main_n, main_pos, main_neg = self.main_denominator
        title = (
            "Preterm continuous decision support | not-yet-delivered sensitivity"
            if sensitivity
            else f"Preterm continuous decision support | all {len(self.models)} frozen models"
        )
        subtitle = (
            "Compatible parsing; changing cohort at each cutoff; AUROC at <37 is undefined (no positives)."
            if sensitivity
            else f"Compatible parsing; fixed test cohort: {main_n:,} cases ({main_pos:,} positive / {main_neg:,} negative) at each cutoff."
        )
        fig.text(0.055, 0.948, title, fontsize=19, fontweight="bold", color="#182333")
        fig.text(0.055, 0.904, subtitle, fontsize=11.5, color="#4E5B6D")
        fig.text(
            0.055,
            0.268,
            "Each point uses all available history with GA < b. AUROC uses each model's observed score subset; see score_coverage.",
            fontsize=10,
            color="#4E5B6D",
        )
        footer = (
            "NA values remain gaps; HuatuoGPT-Vision-34B has no qualified continuous scores. "
            "Frozen test results are descriptive."
        )
        if not sensitivity:
            footer += "\nRetrospective history expansion; later fixed-cohort cutoffs include delivered cases."
        fig.text(
            0.055,
            0.021 if sensitivity else 0.035,
            footer,
            fontsize=9,
            color="#687487",
            va="baseline" if sensitivity else "top",
        )
        self.legend(fig, anchor=(0.5, 0.055))
        self.save(fig, name, preview=not sensitivity)

    def nine_metrics(self) -> None:
        name = "all_nine_metrics"
        fig, axes = plt.subplots(3, 3, figsize=(19, 17))
        fig.subplots_adjust(left=0.055, right=0.982, top=0.908, bottom=0.188, hspace=0.38, wspace=0.18)
        for offset, (ax, (metric, title)) in enumerate(zip(axes.flat, METRICS, strict=True)):
            self.axis(ax, f"{chr(65 + offset)}  {title}")
            self.all_models(ax, name, metric, MAIN, metric, self.indexes["nine_main"])
            if offset % 3 == 0:
                ax.set_ylabel("Metric value", fontsize=11)
        fig.text(
            0.055,
            0.969,
            "Preterm continuous decision support | nine classification metrics",
            fontsize=20,
            fontweight="bold",
            color="#182333",
        )
        main_n = self.main_denominator[0]
        fig.text(
            0.055,
            0.943,
            f"Compatible parsing; fixed {main_n:,} cases per cutoff; all classification failures remain in the denominator.",
            fontsize=11.5,
            color="#4E5B6D",
        )
        fig.text(
            0.055,
            0.135,
            "F1 / recall / precision refer to the positive class. Undefined values are gaps; defined zero values are retained. "
            "Retrospective; later cutoffs include delivered cases.",
            fontsize=10,
            color="#4E5B6D",
        )
        self.legend(fig, anchor=(0.5, 0.018))
        self.save(fig, name)

    def model_panels(self) -> None:
        name = "model_panels"
        n_models = len(self.models)
        n_cols = min(5, max(1, n_models))
        n_rows = math.ceil((n_models + 2) / n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.0 * n_cols, 3.4 * n_rows))
        flat_axes = list(np.ravel(axes))
        fig.subplots_adjust(left=0.04, right=0.985, top=0.91, bottom=0.055, hspace=0.66, wspace=0.25)
        index = self.indexes["main"]
        for offset, model in enumerate(self.models):
            ax = flat_axes[offset]
            self.axis(ax, f"{offset + 1:02d}  {self.styles[model]['label']}", small=True)
            for metric in ("macro_f1", "roc_auc"):
                self.curve(ax, name, model, MAIN, model, metric, index, ci=True, panel_metric=True)
            if model == "huatuogpt-v-34b":
                ax.text(
                    0.04, 0.89, "AUROC: NA (no qualified scores)", transform=ax.transAxes, fontsize=8, color="#596678"
                )
            if offset % n_cols == 0:
                ax.set_ylabel("Metric value", fontsize=9)
        for ax in flat_axes[n_models:]:
            ax.axis("off")
        if len(flat_axes) > n_models:
            notes = flat_axes[n_models]
            handles = [
                Line2D([], [], color="#475569", marker="o", markersize=5, linewidth=1.8, label="Macro-F1"),
                Line2D(
                    [],
                    [],
                    color="#475569",
                    marker="D",
                    markersize=5,
                    markerfacecolor="white",
                    linewidth=1.8,
                    alpha=0.68,
                    label="AUROC",
                ),
            ]
            notes.legend(handles=handles, loc="upper left", frameon=False, fontsize=11, handlelength=2.5)
            notes.text(
                0.0,
                0.59,
                "Shaded bands: frozen patient\nbootstrap 95% confidence intervals.\n\nPanel order follows the frozen\nmodel catalog (no score ranking).",
                transform=notes.transAxes,
                fontsize=10,
                color="#4E5B6D",
                va="top",
                linespacing=1.4,
            )
        if len(flat_axes) > n_models + 1:
            ref_label = self.styles.get(self.reference_model, {}).get("label", self.reference_model)
            flat_axes[n_models + 1].text(
                0.0,
                0.96,
                f"Fixed cohort: {self.main_denominator[0]:,} cases per cutoff.\n\nAUROC uses observed-score subsets.\nUndefined values remain gaps.\n\n{ref_label} is shown in red.\nAll y axes span 0 to 1.",
                transform=flat_axes[n_models + 1].transAxes,
                fontsize=10,
                color="#4E5B6D",
                va="top",
                linespacing=1.4,
            )
        fig.text(
            0.04,
            0.968,
            "Preterm continuous decision support | each frozen model",
            fontsize=20,
            fontweight="bold",
            color="#182333",
        )
        fig.text(
            0.04,
            0.94,
            "Compatible parsing; Macro-F1 and AUROC with existing 95% confidence intervals. No metrics or intervals were recalculated. "
            "Retrospective; later cutoffs include delivered cases.",
            fontsize=11.5,
            color="#4E5B6D",
        )
        self.save(fig, name)

    def score_coverage(self) -> None:
        name = "score_coverage"
        fig, axes = plt.subplots(1, 2, figsize=(18, 9.2))
        fig.subplots_adjust(left=0.055, right=0.982, top=0.835, bottom=0.35, wspace=0.14)
        for ax, cohort, key, title in zip(
            axes,
            (MAIN, SENSITIVITY),
            ("main", "sensitivity"),
            ("A  Fixed test cohort", "B  Not-yet-delivered sensitivity"),
            strict=True,
        ):
            self.axis(ax, title)
            coverage_index = {}
            for membership, row in self.indexes[key].items():
                coverage_index[membership] = {"score_coverage": repr(int(row["score_n"]) / int(row["n"]))}
            self.all_models(ax, name, key, cohort, "score_coverage", coverage_index)
        axes[0].set_ylabel("Qualified continuous scores / cohort N", fontsize=11)
        fig.text(
            0.055,
            0.948,
            "Preterm continuous decision support | continuous-score coverage",
            fontsize=19,
            fontweight="bold",
            color="#182333",
        )
        fig.text(
            0.055,
            0.904,
            "Coverage is the stored qualified score count divided by the stored cohort denominator; no scores were imputed.",
            fontsize=11.5,
            color="#4E5B6D",
        )
        fig.text(
            0.055,
            0.268,
            "Overlapping curves near 1.0 indicate similar coverage; complete coverage does not make single-class AUROC definable.",
            fontsize=10,
            color="#4E5B6D",
        )
        fig.text(
            0.055,
            0.021,
            "HuatuoGPT-Vision-34B: coverage 0 at every cutoff. At <37, the not-yet-delivered cohort has no positive cases.",
            fontsize=9,
            color="#687487",
        )
        self.legend(fig, anchor=(0.5, 0.055))
        self.save(fig, name)

    def auroc_overview(self, *, sensitivity: bool = False) -> None:
        name = "auroc_sensitivity" if sensitivity else "auroc_overview"
        cohort = SENSITIVITY if sensitivity else MAIN
        index = self.indexes["sensitivity" if sensitivity else "main"]
        fig, ax = plt.subplots(figsize=(14.5, 9.7))
        fig.subplots_adjust(left=0.075, right=0.978, top=0.845, bottom=0.35)
        self.axis(ax, "AUROC")
        self.all_models(ax, name, "roc_auc", cohort, "roc_auc", index)
        ax.set_ylabel("AUROC", fontsize=11)
        title = (
            "Preterm continuous decision support | AUROC sensitivity"
            if sensitivity
            else "Preterm continuous decision support | AUROC"
        )
        main_n, main_pos, main_neg = self.main_denominator
        subtitle = (
            "Not-yet-delivered cohort at each cutoff; AUROC at <37 is undefined (no positive cases)."
            if sensitivity
            else f"Fixed test cohort: {main_n:,} cases ({main_pos:,} positive / {main_neg:,} negative) at every cutoff."
        )
        fig.text(0.075, 0.952, title, fontsize=19, fontweight="bold", color="#182333")
        fig.text(0.075, 0.908, subtitle, fontsize=11.5, color="#4E5B6D")
        fig.text(
            0.075,
            0.266,
            "Compatible parsing. Each point uses all available history with GA < b.\n"
            "AUROC uses each model's observed-score subset; cohort and score coverage counts are retained in the data tables.",
            fontsize=10,
            color="#4E5B6D",
            va="top",
            linespacing=1.35,
        )
        footer = "NA values remain gaps. HuatuoGPT-Vision-34B has no qualified continuous scores."
        if not sensitivity:
            footer += "\nRetrospective history expansion; later fixed-cohort cutoffs include delivered cases."
        self.legend(fig, anchor=(0.5, 0.058), only_auroc=True)
        fig.text(0.075, 0.038, footer, fontsize=9, color="#687487", va="top", linespacing=1.25)
        self.save(fig, name, preview=not sensitivity)

    def auroc_model_panels(self) -> None:
        name = "auroc_model_panels"
        n_models = len(self.models)
        n_cols = min(5, max(1, n_models))
        n_rows = math.ceil((n_models + 2) / n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.0 * n_cols, 3.4 * n_rows))
        flat_axes = list(np.ravel(axes))
        fig.subplots_adjust(left=0.04, right=0.985, top=0.91, bottom=0.055, hspace=0.66, wspace=0.25)
        index = self.indexes["main"]
        for offset, model in enumerate(self.models):
            ax = flat_axes[offset]
            self.axis(ax, f"{offset + 1:02d}  {self.styles[model]['label']}", small=True)
            self.curve(ax, name, model, MAIN, model, "roc_auc", index, ci=True, panel_metric=True)
            if model == "huatuogpt-v-34b":
                ax.text(
                    0.04,
                    0.54,
                    "AUROC: NA\nNo qualified continuous scores",
                    transform=ax.transAxes,
                    fontsize=10,
                    color="#596678",
                    linespacing=1.5,
                )
            if offset % n_cols == 0:
                ax.set_ylabel("AUROC", fontsize=9)
        for ax in flat_axes[n_models:]:
            ax.axis("off")
        if len(flat_axes) > n_models:
            flat_axes[n_models].text(
                0.0,
                0.96,
                "Lines: AUROC.\nShaded bands: existing patient\nbootstrap 95% confidence intervals.\n\nPanel order follows the frozen\nmodel catalog (no score ranking).",
                transform=flat_axes[n_models].transAxes,
                fontsize=10,
                color="#4E5B6D",
                va="top",
                linespacing=1.4,
            )
        if len(flat_axes) > n_models + 1:
            ref_label = self.styles.get(self.reference_model, {}).get("label", self.reference_model)
            flat_axes[n_models + 1].text(
                0.0,
                0.96,
                f"Fixed cohort: {self.main_denominator[0]:,} cases per cutoff.\n\nAUROC uses observed-score subsets.\nNA values remain gaps.\n\n{ref_label} is shown in red.\nAll y axes span 0 to 1.",
                transform=flat_axes[n_models + 1].transAxes,
                fontsize=10,
                color="#4E5B6D",
                va="top",
                linespacing=1.4,
            )
        fig.text(
            0.04,
            0.968,
            "Preterm continuous decision support | AUROC by model",
            fontsize=20,
            fontweight="bold",
            color="#182333",
        )
        fig.text(
            0.04,
            0.94,
            "Compatible parsing; existing 95% confidence intervals. Retrospective; later fixed-cohort cutoffs include delivered cases.",
            fontsize=11.5,
            color="#4E5B6D",
        )
        self.save(fig, name)


def write_readme(
    out: Path,
    *,
    model_count: int,
    weeks: tuple[int, ...],
    main_denominator: tuple[int, int, int],
    auroc_only: bool = False,
) -> None:
    figures = (
        "- `auroc_overview`: primary AUROC comparison.\n"
        "- `auroc_model_panels`: per-model AUROC with existing 95% confidence intervals.\n"
        "- `auroc_sensitivity`: AUROC among cases not yet delivered at each cutoff."
        if auroc_only
        else "- `overview`: primary Macro-F1 and AUROC.\n"
        "- `all_nine_metrics`: classification and ranking metrics.\n"
        "- `model_panels`: per-model Macro-F1/AUROC with existing 95% confidence intervals.\n"
        "- `sensitivity_overview`: results among cases not yet delivered at each cutoff.\n"
        "- `score_coverage`: observed-score counts divided by each cohort denominator."
    )
    command_option = " --auroc-only" if auroc_only else ""
    main_n, main_pos, main_neg = main_denominator
    text = f"""# Continuous preterm decision support

Existing results for {model_count} frozen models at {len(weeks)} cutoffs. The primary cohort contains
{main_n:,} test cases ({main_pos:,} positive, {main_neg:,} negative), using compatible parsing.

Figures are in `figures/` as PNG, PDF and SVG:

{figures}

Each cutoff b = 25…37 includes evidence strictly before gestational week b.
Later primary-cohort cutoffs include already delivered cases, so these curves
describe retrospective accumulated evidence. The not-yet-delivered sensitivity
cohort changes at each cutoff; at <37 weeks it has no positives and AUROC is undefined.

Classification failures remain in the full denominator. AUROC uses each model's
available continuous scores; consult the coverage counts. Undefined values stay
missing, including HuatuoGPT-Vision-34B AUROC/AP. Precision is undefined when no
positive prediction exists. Confidence intervals come from the supplied tables.
The frozen catalog sets model order; these test results must not guide selection.

`data/` contains the source tables (AUROC fields only in AUROC mode), model catalog
and plotting styles. `plot_points.csv` records plotted coordinates and intervals;
`FIGURE_AUDIT.json` records source counts, denominators, missingness and exports.

Replot from the repository:

```bash
uv run --no-sync clinmaia analysis.preterm-curves --data-dir /path/to/tables --output-dir /path/to/new/figures{command_option}
```

The exported `plot.py` also runs beside `data/` with
`uv run --no-sync python /absolute/path/plot.py{command_option}`
(requires matplotlib, numpy and Pillow).
"""
    (out / "README.md").write_text(text, encoding="utf-8")


def write_coverage_table(out: Path, indexes: dict, models: list[str], weeks: tuple[int, ...] = WEEKS) -> None:
    fields = (
        "model",
        "cohort",
        "parse_view",
        "cutoff_exclusive_week",
        "n",
        "positive",
        "negative",
        "score_n",
        "score_positive",
        "score_negative",
        "missing_score",
        "score_coverage",
    )
    rows = []
    for key in ("main", "sensitivity"):
        for model in models:
            for week in weeks:
                row = indexes[key][(model, week)]
                rows.append(
                    {
                        **{field: row[field] for field in fields if field != "score_coverage"},
                        "score_coverage": repr(int(row["score_n"]) / int(row["n"])),
                    }
                )
    write_csv(out / "data" / "score_coverage.csv", rows, fields)


def audit_payload(
    tables: dict, models: list[str], checks: dict, renderer: Renderer, *, auroc_only: bool = False
) -> dict:
    indexes = checks["indexes"]
    weeks = checks["weeks"]
    point_counts: dict[str, dict[str, Any]] = {}
    for point in renderer.points:
        key = f"{point['figure']}/{point['panel']}/{point['metric']}"
        counts = point_counts.setdefault(key, {"slots": 0, "finite": 0, "missing": 0, "models": []})
        counts["slots"] += 1
        counts["finite" if point["y"] != "" else "missing"] += 1
        if point["model"] not in counts["models"]:
            counts["models"].append(point["model"])
    cohorts = {}
    for key, cohort in (("main", MAIN), ("sensitivity", SENSITIVITY)):
        index = indexes[key]
        per_cutoff = []
        for week in weeks:
            denominators = {
                (row["n"], row["positive"], row["negative"]) for (model, b), row in index.items() if b == week
            }
            if len(denominators) != 1:
                raise ValueError("Cohort denominators vary across models at the same cutoff.")
            n, positive, negative = next(iter(denominators))
            per_cutoff.append(
                {"cutoff_exclusive_week": week, "n": int(n), "positive": int(positive), "negative": int(negative)}
            )
        models_audit = []
        for model in models:
            rows = [index[(model, week)] for week in weeks]
            models_audit.append(
                {
                    "model": model,
                    "windows": len(rows),
                    "score_n_by_week": [int(row["score_n"]) for row in rows],
                    "missing_score_by_week": [int(row["missing_score"]) for row in rows],
                    "missing_auroc_weeks": [week for week, row in zip(weeks, rows, strict=True) if not row["roc_auc"]],
                    "invalid_positive_by_week": [int(row["invalid_positive"]) for row in rows],
                    "invalid_negative_by_week": [int(row["invalid_negative"]) for row in rows],
                }
            )
        cohorts[cohort] = {"model_windows": len(index), "denominators": per_cutoff, "models": models_audit}
    missing = {}
    if not auroc_only:
        for cohort, key in ((MAIN, "nine_main"), (SENSITIVITY, "nine_sensitivity")):
            missing[cohort] = {
                metric: sum(not row[metric] for row in indexes[key].values()) for metric, label in METRICS
            }
    payload = {
        "status": "GENERATED_AGGREGATE_FIGURES_PENDING_INDEPENDENT_VISUAL_REVIEW",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "models": models,
        "model_count": len(models),
        "cutoff_exclusive_weeks": list(weeks),
        "parse_view": "compatible",
        "y_axis_limits": [0, 1],
        "sources": [{"file": filename, "rows": len(rows)} for filename, rows in tables.items()],
        "cohorts": cohorts,
        "actual_line_points": point_counts,
        "actual_line_point_slots_total": len(renderer.points),
        "actual_line_points_finite_total": sum(point["y"] != "" for point in renderer.points),
        "exports": renderer.exports,
        "export_counts": dict(Counter(exported["format"] for exported in renderer.exports)),
        "actions": {
            "reran_inference": False,
            "rescored_patients": False,
            "recomputed_bootstrap": False,
            "imputed_missing_values": False,
            "computed_content_summaries": False,
            "ran_code_test_suites": False,
            "read_patient_level_data": False,
        },
    }
    if auroc_only:
        payload["plot_mode"] = "auroc_only"
        payload["delivered_metric_fields"] = ["roc_auc", "roc_auc_ci_low", "roc_auc_ci_high"]
        payload["source_projection_fields"] = list(AUROC_FIELDS)
        payload["auroc_missing_counts"] = {
            MAIN: sum(not row["roc_auc"] for row in indexes["main"].values()),
            SENSITIVITY: sum(not row["roc_auc"] for row in indexes["sensitivity"].values()),
        }
    else:
        payload["source_nine_vs_ci_max_absolute_numeric_difference"] = checks["max_source_numeric_difference"]
        payload["nine_metric_missing_counts"] = missing
    return payload


def resolve_source_names(data_dir: Path, *, auroc_only: bool) -> tuple[str, ...]:
    if auroc_only:
        return AUROC_SOURCE_NAMES
    names = list(SOURCE_FILES)
    if (data_dir / DEFAULT_ALL_METRICS_SOURCE).is_file():
        names.append(DEFAULT_ALL_METRICS_SOURCE)
    else:
        names.extend(sorted(path.name for path in data_dir.glob("source_all_metrics_*.csv") if path.is_file()))
    return tuple(names)


def main() -> None:
    script_path = Path(__file__).resolve()
    portable = (script_path.parent / "data" / "continuous_main_auroc.csv").is_file()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--auroc-only", action="store_true", help="Render only frozen AUROC comparisons and AUROC confidence intervals."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=script_path.parent / "data" if portable else None,
        required=not portable,
        help="Prepared final metric tables and model catalogue",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--reference-model",
        default=None,
        help="Model identifier highlighted in red (defaults to clinmaia if present, else the first catalog model).",
    )
    args = parser.parse_args()
    auroc_only = args.auroc_only or (portable and not (script_path.parent / "data" / "overall_metrics.csv").is_file())
    default_out = script_path.parent if portable else args.data_dir.parent / "preterm_curves"
    out = (args.output_dir or default_out).resolve()
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    tables = {}
    source_origins = {}
    source_names = resolve_source_names(args.data_dir, auroc_only=auroc_only)
    for filename in source_names:
        origin = args.data_dir / filename
        source_origins[filename] = str(origin.resolve(strict=True))
        destination = data_dir / filename
        if auroc_only and filename != "model_catalog.csv":
            rows = read_csv(origin)
            projected = [{field: row[field] for field in AUROC_FIELDS} for row in rows]
            write_csv(destination, projected, AUROC_FIELDS)
        elif origin.resolve() != destination.resolve():
            shutil.copyfile(origin, destination)
        tables[filename] = read_csv(destination)
    catalog = tables["model_catalog.csv"]
    models = [row["model"] for row in catalog]
    checks = check_auroc_sources(tables, models) if auroc_only else check_sources(tables, models)
    if args.reference_model is not None:
        if args.reference_model not in models:
            raise ValueError(f"Reference model {args.reference_model!r} is not in model_catalog.csv")
        reference_model = args.reference_model
    elif DEFAULT_REFERENCE_MODEL in models:
        reference_model = DEFAULT_REFERENCE_MODEL
    else:
        reference_model = models[0]
    styles = model_styles(catalog, reference_model=reference_model)
    style_rows = [
        dict(
            row,
            plot_label=styles[row["model"]]["label"],
            color=styles[row["model"]]["color"],
            linestyle=styles[row["model"]]["linestyle"],
            linewidth=styles[row["model"]]["linewidth"],
        )
        for row in catalog
    ]
    write_csv(data_dir / "model_styles.csv", style_rows, list(style_rows[0]))
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.titleweight": "bold",
        }
    )
    renderer = Renderer(
        out,
        models,
        styles,
        checks["indexes"],
        reference_model=reference_model,
        weeks=checks["weeks"],
        main_denominator=checks["main_denominator"],
        auroc_only=auroc_only,
    )
    if auroc_only:
        renderer.auroc_overview()
        renderer.auroc_model_panels()
        renderer.auroc_overview(sensitivity=True)
        write_coverage_table(out, checks["indexes"], models, checks["weeks"])
        write_readme(
            out,
            model_count=len(models),
            weeks=checks["weeks"],
            main_denominator=checks["main_denominator"],
            auroc_only=True,
        )
    else:
        renderer.overview()
        renderer.nine_metrics()
        renderer.model_panels()
        renderer.overview(sensitivity=True)
        renderer.score_coverage()
        write_readme(
            out,
            model_count=len(models),
            weeks=checks["weeks"],
            main_denominator=checks["main_denominator"],
        )
    write_csv(out / "plot_points.csv", renderer.points, POINT_FIELDS)
    audit = audit_payload(tables, models, checks, renderer, auroc_only=auroc_only)
    for source in audit["sources"]:
        source["source_path"] = source_origins[source["file"]]
    (out / "FIGURE_AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    portable_script = out / "plot.py"
    if portable_script.resolve() != script_path:
        shutil.copyfile(script_path, portable_script)
    print(
        json.dumps(
            {
                "output_dir": str(out),
                "model_count": len(models),
                "model_windows": len(checks["indexes"]["main"]),
                "exports": audit["export_counts"],
                "actual_line_point_slots": len(renderer.points),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
