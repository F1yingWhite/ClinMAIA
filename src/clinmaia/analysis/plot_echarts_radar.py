from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from clinmaia.config import find_repository_root as find_repo_root
from clinmaia.constants import TASK_KEYS, validate_task_id


class ScoreRow(TypedDict):
    model: str
    coverage: NotRequired[float]
    mean_score: float
    scores: list[float | None]


def _default_root() -> Path:
    try:
        return find_repo_root(Path(__file__))
    except FileNotFoundError:
        return Path.cwd()


ROOT = _default_root()
DEFAULT_INPUT = ROOT / "outputs/figures/non_finetuned_ability_scores.csv"
DEFAULT_OUTPUT = ROOT / "outputs/figures/non_finetuned_ability_radar_echarts.html"
DEFAULT_EXCEL = ROOT / "outputs/reports/workbooks/benchmark_results.xlsx"
DEFAULT_EXCEL_OUTPUT = ROOT / "outputs/figures/all_tasks_ability_radar_echarts.html"
MINMAX_FLOOR = 0.2

CATEGORY_ORDER = ["timeseries", "text", "genetics", "imaging"]
CATEGORY_LABELS = {
    "timeseries": "Time Series",
    "text": "Text",
    "genetics": "Genetics",
    "imaging": "Imaging",
}
MODALITY_ALIASES = {
    "timeseries": "timeseries",
    "time series": "timeseries",
    "time-series": "timeseries",
    "time_series": "timeseries",
    "text": "text",
    "clinical text": "text",
    "genetics": "genetics",
    "genetic": "genetics",
    "genomics": "genetics",
    "imaging": "imaging",
    "image": "imaging",
    "vision": "imaging",
}
TASK_MODALITY_MAP = {
    "M1-01": "text",
    "M1-02": "timeseries",
    "M1-03": "text",
    "M1-04": "timeseries",
    "M1-05": "text",
    "M1-06": "text",
    "M1-07": "text",
    "M2-01": "imaging",
    "M2-02": "imaging",
    "M2-03": "imaging",
    "M2-04": "imaging",
    "M2-05": "imaging",
    "M2-06": "genetics",
    "M2-07": "genetics",
    "M2-08": "genetics",
    "M2-09": "imaging",
    "M3-01": "imaging",
    "M3-02": "timeseries",
    "M3-03": "timeseries",
    "M3-04": "timeseries",
    "M4-01": "text",
    "M4-02": "text",
    "M4-03": "timeseries",
    "M4-04": "timeseries",
    "M4-05": "text",
    "M4-06": "text",
    "M4-07": "timeseries",
    "M5-01": "timeseries",
    "M5-02": "timeseries",
    "M5-03": "timeseries",
    "M5-04": "timeseries",
    "M5-05": "text",
    "M5-06": "text",
    "M5-07": "imaging",
}

TASK_LABELS = {
    "M1-04 BP": "M1-04 Blood pressure",
    "M1-02 Insulin": "M1-02 Insulin",
    "M3-02 Growth": "M3-02 Fetal growth",
    "M3-03 UA Flow": "M3-03 UA flow",
    "M4-03 CTG": "M4-03 CTG grading",
    "M4-04 Acidosis": "M4-04 Acidosis",
    "M4-01 Delivery": "M4-01 Delivery",
    "M4-07 Bleeding": "M4-07 Bleeding",
    "M5-01 Apgar": "M5-01 Apgar",
    "M5-02 Asphyxia": "M5-02 Asphyxia",
    "M5-04 Bilirubin": "M5-04 Bilirubin",
}

MODEL_COLORS = {
    "Qwen3-30B": "#8E63D9",
    "Hulu-Med-14B": "#E85C72",
    "LingShu-32B": "#35B779",
    "Qwen2.5-VL-7B": "#4F7FE8",
    "Qwen2.5-VL-32B": "#F39C34",
    "InternVL3-14B": "#1EA7A8",
    "InternVL3-38B": "#7D8797",
    "ours": "#D94C4C",
    "Qwen2.5VL-7B": "#4F7FE8",
    "Qwen2.5V-32B": "#F39C34",
    "Lingshu-32B": "#35B779",
    "Hulu-Med-7B": "#C97E3A",
    "HuatuoGPT-V-34B": "#7D8797",
    "Hulu-30A3": "#B66BE8",
    "InternVL3-9B": "#1C8B62",
    "Qwen3.5-4B": "#F39C35",
    "Qwen3.5-9B": "#C55A93",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a paper-style ECharts radar chart.")
    parser.add_argument("--source", choices=["csv", "excel"], default="csv")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--excel", type=Path, default=DEFAULT_EXCEL)
    parser.add_argument("--sheet", default="Summary")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Models to plot. Defaults to the top 4 by mean_score.",
    )
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--max-axes", type=int, default=0, help="0 means no limit.")
    parser.add_argument(
        "--normalization",
        choices=["academic", "minmax"],
        default="academic",
        help="academic uses natural metric scales where possible and robust scaling for error metrics.",
    )
    parser.add_argument("--title", default="ClinMAIA Benchmark Radar")
    parser.add_argument(
        "--split-modalities",
        action="store_true",
        help="When reading Excel, also write modality-based radar HTML files.",
    )
    return parser.parse_args(argv)


def read_scores(path: Path) -> tuple[list[str], list[ScoreRow]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV: {path}")
        task_cols = [col for col in reader.fieldnames if col not in {"model", "mean_score"}]
        for column in task_cols:
            task_id = validate_task_id(column.split(" ", 1)[0])
            if task_id not in TASK_KEYS:
                raise ValueError(f"Unknown prediction task ID in {path}: {task_id!r}")
        rows: list[ScoreRow] = []
        for row in reader:
            rows.append(
                {
                    "model": row["model"],
                    "coverage": 1.0,
                    "mean_score": float(row.get("mean_score") or 0),
                    "scores": [float(row.get(col) or 0) for col in task_cols],
                }
            )
    return task_cols, rows


def safe_float(value: Any) -> float:
    if value is None:
        return math.nan
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or text == "-":
        return math.nan
    text = text.replace("％", "%").replace("，", ",")
    try:
        return float(text)
    except ValueError:
        # Accept scores with trailing source notes, e.g. "0.763 (Qwen3.5-4B)".
        match = re.match(r"^[\s\(（]*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(%)?", text)
        if not match:
            return math.nan
        number = float(match.group(1))
        if match.group(2):
            return number / 100.0
        return number


def compact_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def short_task_name(text: str) -> str:
    lowered = compact_text(text).lower()
    mapping = [
        ("blood pressure", "BP"),
        ("gestational diabetes", "GDM"),
        ("insulin", "Insulin"),
        ("pre-eclampsia", "EOPE/GH"),
        ("preterm birth", "sPTB"),
        ("nutrition", "Nutrition"),
        ("infection", "Infection"),
        ("thrombo", "Thrombosis"),
        ("localisation", "Fetal seg."),
        ("localization", "Fetal seg."),
        ("segmentation", "Fetal seg."),
        ("ultrasound plane", "US planes"),
        ("head circumference", "Head circ."),
        ("ultrasound report", "US report"),
        ("mri", "MRI report"),
        ("nipt", "NIPT"),
        ("cma", "CMA/CNV"),
        ("cnv", "CMA/CNV"),
        ("wes", "WES"),
        ("structural anomal", "FSA risk"),
        ("amniotic fluid", "AFV"),
        ("fetal growth trajectory", "Growth traj."),
        ("fetal growth", "Fetal growth"),
        ("placenta", "Placenta"),
        ("doppler", "UA flow"),
        ("vbac", "VBAC"),
        ("ctg", "CTG"),
        ("cardiotocography", "CTG"),
        ("acid", "Acidosis"),
        ("delivery", "Delivery"),
        ("postpartum hemorrhage", "PPH"),
        ("postpartum haemorrhage", "PPH"),
        ("pph", "PPH"),
        ("bleeding", "Bleeding"),
        ("hemorrhage", "Haemorrhage"),
        ("haemorrhage", "Haemorrhage"),
        ("cervix", "Cervix"),
        ("apgar", "Apgar"),
        ("asphyxia", "Asphyxia"),
        ("bilirubin", "Bilirubin"),
        ("jaundice", "Jaundice"),
        ("lactation", "Feeding"),
        ("necrot", "FI/NEC"),
        ("pneumonia", "Pneumonia"),
    ]
    for key, label in mapping:
        if key in lowered:
            return label
    cleaned = re.sub(r"^\d+(\.\d+)?\s*", "", compact_text(text))
    return cleaned[:16] if cleaned else "Task"


def short_metric_name(text: str) -> str:
    cleaned = compact_text(text)
    if not cleaned:
        return ""
    if "Balanced Accuracy" in cleaned:
        return "Bal. Acc"
    if "jaccard" in cleaned.lower():
        return "Jaccard"
    metric_map = [
        ("Macro-F1", "Macro-F1"),
        ("BERTScore", "BERTScore"),
        ("AUROC", "AUROC"),
        ("Weighted Jaccard", "W-Jaccard"),
        ("Weighted Hit", "W-Hit"),
        ("Jaccard", "Jaccard"),
        ("DICE", "Dice"),
        ("Dice", "Dice"),
        ("IoU", "IoU"),
        ("MAPE", "MAPE"),
        ("RMSE", "RMSE"),
        ("R^2", "R2"),
        ("R²", "R2"),
        ("F1", "F1"),
        ("MAE", "MAE"),
        ("AP", "AP"),
        ("Acc", "Acc"),
        ("Hit", "Hit"),
        ("R@1", "R@1"),
        ("R@3", "R@3"),
        ("MRR", "MRR"),
        ("hc18", "MAE"),
        ("cervix", "Cervix"),
        ("fundus", "Fundus"),
        ("chest_xray", "CXR"),
    ]
    for key, label in metric_map:
        if key in cleaned:
            return label
    return cleaned[:12]


def axis_label_from_task_id(task_id: str, metric_name: str) -> str:
    label = validate_task_id(task_id)
    metric_label = short_metric_name(metric_name)
    if metric_label:
        label = f"{label}\n{metric_label}"
    return label


def category_from_modality(modality: Any, task_id: str | None = None) -> str:
    modality_text = compact_text(modality).lower()
    if modality_text in MODALITY_ALIASES:
        return MODALITY_ALIASES[modality_text]
    for alias, category in MODALITY_ALIASES.items():
        if alias in modality_text:
            return category
    if task_id and task_id in TASK_MODALITY_MAP:
        return TASK_MODALITY_MAP[task_id]
    return "text"


def lower_is_better(task_name: str, metric_name: str) -> bool:
    text = f"{task_name} {metric_name}".lower()
    return any(marker in text for marker in ["mae", "rmse", "mape", "hc18"])


def clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def metric_kind(task_name: str, metric_name: str) -> str:
    text = f"{task_name} {metric_name}".lower()
    if any(marker in text for marker in ["mae", "rmse", "mape", "hc18"]):
        return "error"
    if "r^2" in text or "r²" in text:
        return "r2"
    if any(
        marker.lower() in text
        for marker in [
            "Accuracy",
            "Balanced Accuracy",
            "Macro-F1",
            "BERTScore",
            "AUROC",
            "AP",
            "F1",
            "DICE",
            "Dice",
            "IoU",
            "Jaccard",
            "Acc",
            "Hit",
            "R@1",
            "R@3",
            "MRR",
            "cervix",
            "fundus",
            "chest_xray",
        ]
    ):
        return "bounded_high"
    return "bounded_high"


def robust_error_scores(values: list[float]) -> list[float | None]:
    valid = [value for value in values if math.isfinite(value)]
    if not valid:
        return [None] * len(values)
    if len(valid) == 1:
        return [1.0 if math.isfinite(value) else None for value in values]

    import numpy as np

    lo = float(np.percentile(valid, 5))
    hi = float(np.percentile(valid, 95))
    if math.isclose(lo, hi):
        lo = min(valid)
        hi = max(valid)
    if math.isclose(lo, hi):
        return [1.0 if math.isfinite(value) else None for value in values]

    return [clip01((hi - value) / (hi - lo)) if math.isfinite(value) else None for value in values]


def academic_normalize(values: list[float], task_name: str, metric_name: str) -> list[float | None]:
    kind = metric_kind(task_name, metric_name)
    if kind == "error":
        return robust_error_scores(values)
    if kind == "r2":
        return [clip01(value) if math.isfinite(value) else None for value in values]
    return [clip01(value) if math.isfinite(value) else None for value in values]


def minmax_normalize(values: list[float], direction: str) -> list[float | None]:
    valid = [value for value in values if math.isfinite(value)]
    if not valid:
        return [None] * len(values)
    lo = min(valid)
    hi = max(valid)
    scores: list[float | None] = []
    for value in values:
        if not math.isfinite(value):
            scores.append(None)
            continue
        if math.isclose(lo, hi):
            score = 1.0
        elif direction == "low":
            score = (hi - value) / (hi - lo)
        else:
            score = (value - lo) / (hi - lo)
        scores.append(MINMAX_FLOOR + score * (1.0 - MINMAX_FLOOR))
    return scores


def read_excel_score_data(
    path: Path,
    sheet: str,
    max_axes: int,
    normalization: str,
) -> tuple[list[dict[str, Any]], list[ScoreRow]]:
    from openpyxl import load_workbook

    workbook = load_workbook(path, data_only=True)
    ws = workbook[sheet]

    model_rows: list[tuple[int, str]] = []
    for row_idx in range(5, ws.max_row + 1):
        label = compact_text(ws.cell(row_idx, 1).value)
        if not label:
            break
        model_rows.append((row_idx, label))

    axes: list[dict[str, Any]] = []
    current_modality = ""
    current_task_id: str | None = None
    current_task_name = ""
    for col_idx in range(2, ws.max_column + 1):
        modality = compact_text(ws.cell(1, col_idx).value)
        task_name = compact_text(ws.cell(3, col_idx).value)
        metric_name = compact_text(ws.cell(4, col_idx).value)
        task_id = ws.cell(2, col_idx).value

        if task_name in {"Obs-Score", "Scored samples"}:
            break
        if modality:
            current_modality = modality
        if task_name:
            current_task_name = task_name
        if task_id not in (None, ""):
            current_task_id = validate_task_id(task_id)

        raw_values = [safe_float(ws.cell(row_idx, col_idx).value) for row_idx, _ in model_rows]
        if not any(math.isfinite(value) for value in raw_values):
            continue

        if current_task_id is None:
            raise ValueError(f"Missing task ID in workbook column {col_idx}: {path}")
        direction = "low" if lower_is_better(current_task_name, metric_name) else "high"
        axes.append(
            {
                "label": axis_label_from_task_id(current_task_id, metric_name),
                "task_id": current_task_id,
                "modality": current_modality,
                "category": category_from_modality(current_modality, current_task_id),
                "task_name": current_task_name,
                "metric_name": metric_name,
                "values": raw_values,
                "direction": direction,
            }
        )

    if max_axes > 0:
        axes = axes[:max_axes]

    if normalization == "academic":
        normalized_by_axis = [
            academic_normalize(axis["values"], axis["task_name"], axis["metric_name"]) for axis in axes
        ]
    else:
        normalized_by_axis = [minmax_normalize(axis["values"], axis["direction"]) for axis in axes]
    rows: list[ScoreRow] = []
    for model_idx, (_, model) in enumerate(model_rows):
        scores = [axis_scores[model_idx] for axis_scores in normalized_by_axis]
        coverage = sum(math.isfinite(axis["values"][model_idx]) for axis in axes) / len(axes) if axes else 0.0
        rows.append(
            {
                "model": model,
                "coverage": coverage,
                "mean_score": (
                    sum(score for score in scores if score is not None) / sum(score is not None for score in scores)
                    if any(score is not None for score in scores)
                    else 0.0
                ),
                "scores": scores,
            }
        )

    return axes, rows


def read_excel_scores(
    path: Path,
    sheet: str,
    max_axes: int,
    normalization: str,
) -> tuple[list[str], list[ScoreRow]]:
    axes, rows = read_excel_score_data(path, sheet, max_axes, normalization)
    return [str(axis["label"]) for axis in axes], rows


def select_rows(
    rows: list[ScoreRow],
    models: list[str] | None,
    top_k: int,
) -> list[ScoreRow]:
    if models:
        by_model = {str(row["model"]): row for row in rows}
        return [by_model[name] for name in models if name in by_model]
    if any("coverage" in row for row in rows):
        selected = sorted(
            rows,
            key=lambda row: (float(row.get("coverage", 0.0)), float(row["mean_score"])),
            reverse=True,
        )[:top_k]
        by_model = {str(row["model"]): row for row in rows}
        ours = by_model.get("ours")
        selected_names = {str(row["model"]) for row in selected}
        if ours is not None and "ours" not in selected_names:
            selected = selected[:-1] + [ours] if len(selected) >= top_k else selected + [ours]
        if ours is not None and any(str(row["model"]) == "ours" for row in selected):
            selected = [ours] + [row for row in selected if str(row["model"]) != "ours"]
        return selected
    return sorted(rows, key=lambda row: float(row["mean_score"]), reverse=True)[:top_k]


def subset_rows(rows: list[ScoreRow], indices: list[int]) -> list[ScoreRow]:
    subset: list[ScoreRow] = []
    for row in rows:
        scores = row["scores"]
        if not isinstance(scores, list):
            continue
        selected_scores = [scores[index] for index in indices]
        valid_scores = [score for score in selected_scores if score is not None]
        subset.append(
            {
                **row,
                "coverage": len(valid_scores) / len(selected_scores) if selected_scores else 0.0,
                "mean_score": sum(valid_scores) / len(valid_scores) if valid_scores else 0.0,
                "scores": selected_scores,
            }
        )
    return subset


def modality_output_path(output: Path, category: str) -> Path:
    return output.with_name(f"{output.stem}_{category}{output.suffix}")


def _safe_script_json(payload: Any) -> str:
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    return (
        rendered.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def make_html(title: str, task_cols: list[str], rows: list[ScoreRow]) -> str:
    series_data = []
    colors = []
    axis_count = len(task_cols)
    axis_max = 1.04 if axis_count >= 24 else 1.0
    indicators = [{"name": TASK_LABELS.get(col, col), "max": axis_max} for col in task_cols]
    figure_width = 2100 if axis_count >= 24 else 1320
    figure_height = 1320 if axis_count >= 24 else 980
    axis_font_size = 11 if axis_count >= 24 else 14
    radius = "40%" if axis_count >= 24 else "60%"
    center_y = "50%" if axis_count >= 24 else "50%"
    label_offset = 76 if axis_count >= 24 else 46
    title_top = 34 if axis_count >= 24 else 24
    legend_bottom = 42 if axis_count >= 24 else 28
    for row in rows:
        model = str(row["model"])
        color = MODEL_COLORS.get(model, "#666666")
        colors.append(color)
        series_data.append(
            {
                "name": model,
                "value": row["scores"],
                "lineStyle": {"width": 2.6, "color": color},
                "areaStyle": {"opacity": 0.18, "color": color},
                "itemStyle": {"color": color},
                "symbol": "none",
                "label": {
                    "show": model == "ours",
                    "color": color,
                    "fontSize": 10,
                    "fontWeight": 600,
                    "formatter": "__RADAR_VALUE_LABEL__",
                },
            }
        )

    payload = {
        "title": title,
        "colors": colors,
        "legend": [str(row["model"]) for row in rows],
        "indicators": indicators,
        "seriesData": series_data,
    }

    safe_title = html.escape(title, quote=True).replace("\u2028", "&#8232;").replace("\u2029", "&#8233;")
    payload_json = _safe_script_json(payload)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{safe_title}</title>
  <script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>
  <style>
    html, body {{
      margin: 0;
      background: #ffffff;
      font-family: Arial, Helvetica, sans-serif;
      color: #222222;
    }}
    .figure {{
      width: {figure_width}px;
      height: {figure_height}px;
      margin: 0 auto;
      position: relative;
      background: #ffffff;
    }}
    #chart {{
      width: 100%;
      height: 100%;
    }}
    .toolbar {{
      position: absolute;
      right: 28px;
      top: 24px;
      display: flex;
      gap: 8px;
      z-index: 2;
    }}
    button {{
      border: 1px solid #d0d7de;
      background: #ffffff;
      border-radius: 6px;
      padding: 7px 10px;
      font-size: 13px;
      cursor: pointer;
    }}
    button:hover {{
      background: #f6f8fa;
    }}
  </style>
</head>
<body>
  <div class="figure">
    <div class="toolbar">
      <button onclick="savePng()">PNG</button>
      <button onclick="saveSvg()">SVG</button>
    </div>
    <div id="chart"></div>
  </div>
  <script>
    const DATA = {payload_json};

    const chart = echarts.init(document.getElementById("chart"), null, {{
      renderer: "svg",
      devicePixelRatio: 2
    }});

    function buildRadialAxisLabels() {{
      const width = chart.getWidth();
      const height = chart.getHeight();
      const centerX = width * 0.5;
      const centerY = height * {float(center_y.rstrip("%")) / 100:.4f};
      const radarRadius = Math.min(width, height) * 0.5 * {float(radius.rstrip("%")) / 100:.4f};
      const labelRadius = radarRadius + {label_offset};
      const count = DATA.indicators.length;

      return DATA.indicators.map((indicator, index) => {{
        const axisText = String(indicator.name).replace(/\\s+/g, " ").trim();
        const angleDeg = -90 + index * 360 / count;
        const angleRad = angleDeg * Math.PI / 180;
        const x = centerX + labelRadius * Math.cos(angleRad);
        const y = centerY + labelRadius * Math.sin(angleRad);
        const normalized = (angleDeg + 360) % 360;
        const shouldFlip = normalized > 90 && normalized < 270;
        const rotation = shouldFlip ? angleRad + Math.PI : angleRad;
        const align = shouldFlip ? "right" : "left";
        return {{
          type: "text",
          id: `radial-axis-label-${{index}}`,
          z: 100,
          silent: true,
          x,
          y,
          rotation,
          style: {{
            text: axisText,
            fill: "#202124",
            font: "{axis_font_size}px Arial, Helvetica, sans-serif",
            align,
            verticalAlign: "middle",
            overflow: "none"
          }}
        }};
      }});
    }}

    const option = {{
      color: DATA.colors,
      backgroundColor: "#ffffff",
      title: {{
        text: DATA.title,
        left: "center",
        top: {title_top},
        textStyle: {{
          fontSize: 24,
          fontWeight: 700,
          color: "#202124"
        }}
      }},
      tooltip: {{
        trigger: "item",
        confine: true,
        valueFormatter: value => Number(value).toFixed(3)
      }},
      legend: {{
        data: DATA.legend,
        bottom: {legend_bottom},
        left: "center",
        itemWidth: 22,
        itemHeight: 12,
        textStyle: {{
          fontSize: 16,
          color: "#333333"
        }}
      }},
      radar: {{
        center: ["50%", "{center_y}"],
        radius: "{radius}",
        shape: "circle",
        splitNumber: 2,
        indicator: DATA.indicators,
        axisName: {{
          show: false,
          color: "#222222",
          fontSize: {axis_font_size},
          lineHeight: 14,
          padding: [3, 5]
        }},
        axisLine: {{
          lineStyle: {{
            color: "#c9ced6",
            width: 1
          }}
        }},
        axisTick: {{
          show: true,
          length: 4,
          lineStyle: {{
            color: "#aeb7c3",
            width: 1
          }}
        }},
        axisLabel: {{
          show: true,
          showMinLabel: false,
          showMaxLabel: true,
          color: "#858b93",
          fontSize: 11,
          formatter: value => Number(value).toFixed(1)
        }},
        splitLine: {{
          lineStyle: {{
            color: ["#d9dee7", "#aeb7c3"],
            width: 1
          }}
        }},
        splitArea: {{
          areaStyle: {{
            color: ["rgba(255,255,255,0)", "rgba(255,255,255,0)"]
          }}
        }}
      }},
      series: [{{
        type: "radar",
        data: DATA.seriesData.map(item => ({{
          ...item,
          label: item.label
            ? {{
                ...item.label,
                formatter: value => {{
                  if (typeof value.value === "number") {{
                    return Number(value.value).toFixed(2);
                  }}
                  if (Array.isArray(value.value) && typeof value.dimensionIndex === "number") {{
                    return Number(value.value[value.dimensionIndex]).toFixed(2);
                  }}
                  return "";
                }}
              }}
            : item.label
        }})),
        emphasis: {{
          lineStyle: {{ width: 4 }},
          areaStyle: {{ opacity: 0.28 }}
        }}
      }}]
    }};

    chart.setOption(option);
    chart.setOption({{ graphic: buildRadialAxisLabels() }});
    window.addEventListener("resize", () => {{
      chart.resize();
      chart.setOption({{ graphic: buildRadialAxisLabels() }});
    }});

    function download(url, filename) {{
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    }}

    function savePng() {{
      const url = chart.getDataURL({{
        type: "png",
        pixelRatio: 3,
        backgroundColor: "#ffffff"
      }});
      download(url, "clinmaia_radar.png");
    }}

    function saveSvg() {{
      const svg = document.querySelector("#chart svg").outerHTML;
      const blob = new Blob([svg], {{ type: "image/svg+xml;charset=utf-8" }});
      const url = URL.createObjectURL(blob);
      download(url, "clinmaia_radar.svg");
      URL.revokeObjectURL(url);
    }}
  </script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.source == "excel":
        axes, rows = read_excel_score_data(args.excel, args.sheet, args.max_axes, args.normalization)
        task_cols = [str(axis["label"]) for axis in axes]
        if args.output == DEFAULT_OUTPUT:
            args.output = DEFAULT_EXCEL_OUTPUT
    else:
        axes = []
        task_cols, rows = read_scores(args.input)
        if args.max_axes > 0:
            task_cols = task_cols[: args.max_axes]
            for row in rows:
                scores = row.get("scores")
                if not isinstance(scores, list):
                    raise ValueError("CSV score rows must contain a score list")
                row["scores"] = scores[: args.max_axes]
    selected_rows = select_rows(rows, args.models, args.top_k)
    if not selected_rows:
        raise ValueError("No models selected for plotting.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(make_html(args.title, task_cols, selected_rows), encoding="utf-8")
    print(f"Wrote {args.output}")
    if args.source == "excel" and args.split_modalities:
        for category in CATEGORY_ORDER:
            indices = [idx for idx, axis in enumerate(axes) if axis.get("category") == category]
            if not indices:
                continue
            category_task_cols = [task_cols[index] for index in indices]
            category_rows = subset_rows(rows, indices)
            category_selected_rows = select_rows(category_rows, args.models, args.top_k)
            category_title = f"{CATEGORY_LABELS[category]} Performance Radar"
            category_output = modality_output_path(args.output, category)
            category_output.write_text(
                make_html(category_title, category_task_cols, category_selected_rows),
                encoding="utf-8",
            )
            print(f"Wrote {category_output}")
    print(f"Axes: {len(task_cols)}")
    model_desc = []
    for row in selected_rows:
        coverage = row.get("coverage")
        if isinstance(coverage, (int, float)):
            model_desc.append(f"{row['model']} ({coverage:.1%})")
        else:
            model_desc.append(str(row["model"]))
    print("Models:", ", ".join(model_desc))


if __name__ == "__main__":
    main()
