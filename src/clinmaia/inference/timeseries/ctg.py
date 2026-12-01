"""Render FHR and TOCO sequences into clinical CTG-style PNG images with aligned time axes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _parse_series(values: str | Sequence[float | int | None], low: float, high: float) -> list[float]:
    """Parse a channel while preserving sample indices via ``np.nan`` for missing/invalid entries."""
    raw_values: Sequence[Any] = [item.strip() for item in values.split(",")] if isinstance(values, str) else values
    parsed: list[float] = []
    for item in raw_values:
        if item is None or item == "":
            parsed.append(float(np.nan))
            continue
        try:
            value = float(item)
        except (TypeError, ValueError):
            parsed.append(float(np.nan))
            continue
        if math.isfinite(value) and low <= value <= high:
            parsed.append(value)
        else:
            parsed.append(float(np.nan))
    return parsed


def align_ctg_series(
    fhr: str | Sequence[float | int | None],
    toco: str | Sequence[float | int | None],
) -> tuple[list[float], list[float]]:
    """Parse and index-align FHR and TOCO series without dropping missing samples."""
    fhr_values = _parse_series(fhr, 50.0, 240.0)
    toco_values = _parse_series(toco, 0.0, 100.0)
    seq_len = min(len(fhr_values), len(toco_values))
    return fhr_values[:seq_len], toco_values[:seq_len]


def generate_ctg_image(
    fhr: str | Sequence[float | int | None],
    toco: str | Sequence[float | int | None],
    output_path: str | Path,
    *,
    width: float = 12.8,
    height: float = 9.6,
    dpi: int = 120,
    line_width: float = 1.2,
    min_length: int = 32,
) -> dict[str, Any]:
    """Render index-aligned fetal heart rate and TOCO waveforms into a CTG-style PNG image."""
    fhr_values, toco_values = align_ctg_series(fhr, toco)
    seq_len = len(fhr_values)
    valid_fhr = sum(math.isfinite(v) for v in fhr_values)
    valid_toco = sum(math.isfinite(v) for v in toco_values)
    if seq_len < min_length or min(valid_fhr, valid_toco) < min_length:
        return {
            "status": "too_short",
            "image_path": None,
            "sequence_length": seq_len,
            "valid_fhr_count": valid_fhr,
            "valid_toco_count": valid_toco,
        }

    x = list(range(seq_len))
    xticks = [int(i * seq_len / 6) for i in range(7)]

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(width, height),
        dpi=dpi,
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 2.0], "hspace": 0.02},
    )
    fig.subplots_adjust(top=0.99, bottom=0.035, left=0.05, right=0.995)
    fhr_ax, toco_ax = axes

    paper_bg = "#fff9f1"
    major_grid = "#d7c2be"
    minor_grid = "#eadbd7"
    fig.patch.set_facecolor(paper_bg)
    for ax in axes:
        ax.set_facecolor(paper_bg)
        ax.grid(True, which="major", color=major_grid, linestyle="-", linewidth=0.55, alpha=0.95)
        ax.grid(True, which="minor", color=minor_grid, linestyle="-", linewidth=0.32, alpha=0.95)
        ax.minorticks_on()
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False, length=0)
        ax.tick_params(axis="y", colors="#6c5a57", labelsize=8, length=0)

    fhr_ax.plot(x, fhr_values, color="#aa2e25", linewidth=line_width)
    fhr_ax.axhline(110, color="#c97b5b", linestyle="--", linewidth=0.8, alpha=0.9)
    fhr_ax.axhline(160, color="#c97b5b", linestyle="--", linewidth=0.8, alpha=0.9)
    fhr_ax.set_ylim(50, 210)
    fhr_ax.set_yticks([60, 90, 120, 150, 180, 210])
    fhr_ax.set_ylabel("")

    toco_ax.plot(x, toco_values, color="#1f5f8b", linewidth=line_width)
    toco_ax.set_ylim(0, 100)
    toco_ax.set_yticks([0, 20, 40, 60, 80, 100])
    toco_ax.set_ylabel("")
    toco_ax.set_xticks(xticks)
    toco_ax.set_xticklabels([])

    fig.savefig(out_path, pad_inches=0.1)
    plt.close(fig)

    return {
        "status": "rendered",
        "image_path": str(out_path),
        "sequence_length": seq_len,
        "valid_fhr_count": valid_fhr,
        "valid_toco_count": valid_toco,
        "duration_minutes": round(seq_len / 4.0 / 60.0, 3),
    }
