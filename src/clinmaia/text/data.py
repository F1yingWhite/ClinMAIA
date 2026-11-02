from __future__ import annotations

import argparse
import ast
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

TASK_ORDER = ["task2_1", "task3_1", "task4_1", "task8_lactation", "task8_preterm_gut", "task17_1", "task20_1"]
TASK_NAMES = {
    "task2_1": "Gestational diabetes classification",
    "task3_1": "Immune or infectious disease classification",
    "task4_1": "Critical illness or thrombosis risk classification",
    "task8_lactation": "Lactation-related neonatal outcomes",
    "task8_preterm_gut": "Preterm feeding and gut microbiota outcomes",
    "task17_1": "Trial-of-labour outcome and conversion to caesarean prediction",
    "task20_1": "Postpartum haemorrhage prediction",
}


def normalize_output(output: Any) -> str:
    if isinstance(output, (dict, list)):
        return json.dumps(output, ensure_ascii=False, sort_keys=True)
    return "" if output is None else str(output).strip()


def maybe_load_json(text: Any) -> Any:
    if not isinstance(text, str):
        return text
    s = text.strip()
    if not s:
        return s
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(s)
        except (ValueError, SyntaxError):
            pass
    return s


def leaf_labels(obj: Any) -> list[str]:
    labels: list[str] = []
    if obj is None:
        return labels
    if isinstance(obj, dict):
        for v in obj.values():
            labels.extend(leaf_labels(v))
    elif isinstance(obj, list):
        for v in obj:
            labels.extend(leaf_labels(v))
    else:
        s = str(obj).strip()
        if s:
            labels.append(s)
    return sorted(set(labels))


def infer_task(row: dict[str, Any]) -> str:
    inst = str(row.get("instruction", ""))
    out = normalize_output(row.get("output"))
    blob = inst + "\n" + out
    english = blob.casefold()
    if "妊娠期糖尿病" in blob or "GDM" in blob or "gestational diabetes" in english:
        return "task2_1"
    if ("免疫" in blob and ("感染" in blob or "TORCH" in blob)) or "immune or infectious" in english:
        return "task3_1"
    if (
        "危重症" in blob
        or "血栓风险" in blob
        or ("血栓" in blob and "风险" in blob)
        or "critical illness or thrombosis" in english
    ):
        return "task4_1"
    if (
        "泌乳管理" in blob
        or "新生儿喂养问题" in blob
        or "lactation" in english
        or "neonatal feeding problem" in english
    ):
        return "task8_lactation"
    if (
        "早产儿喂养" in blob
        or "肠道微生态" in blob
        or "坏死性小肠结肠炎" in blob
        or "喂养不耐受" in blob
        or any(
            term in english
            for term in (
                "preterm feeding",
                "preterm_feeding",
                "gut microbiota",
                "gut_microbiota",
                "necrotising enterocolitis",
                "feeding intolerance",
            )
        )
    ):
        return "task8_preterm_gut"
    if (
        "顺转剖" in blob
        or "正常分娩" in blob
        or "试产" in blob
        or "caesarean delivery" in english
        or "normal delivery" in english
    ):
        return "task17_1"
    if "产后出血" in blob or "PPH" in blob or "postpartum haemorrhage" in english:
        return "task20_1"
    return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/train.jsonl")
    ap.add_argument("--output", default="data/train_balanced.jsonl")
    ap.add_argument("--report", default="results/train_balance.json")
    ap.add_argument("--md", default="results/train_balance.md")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-task-target", type=int, default=10000)
    ap.add_argument("--target-task-fraction", type=float, default=0.12)
    ap.add_argument("--task-repeat-cap", type=float, default=3.0)
    ap.add_argument("--label-ratio-floor", type=float, default=0.15)
    ap.add_argument("--label-repeat-cap", type=float, default=4.0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    in_path = Path(args.input)
    out_path = Path(args.output)
    report_path = Path(args.report)
    md_path = Path(args.md)
    task_counts: Counter[str] = Counter()
    exact_counts: dict[str, Counter[str]] = defaultdict(Counter)
    leaf_counts: dict[str, Counter[str]] = defaultdict(Counter)
    offsets_by_task: dict[str, list[int]] = defaultdict(list)
    offsets_by_exact: dict[tuple[str, str], list[int]] = defaultdict(list)
    bad_lines = 0
    total = 0
    print(f"[SCAN] {in_path}", flush=True)
    with in_path.open("rb") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.strip():
                continue
            total += 1
            if total % 100000 == 0:
                print(f"[SCAN] rows={total:,}", flush=True)
            try:
                row = json.loads(line.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                bad_lines += 1
                continue
            task = infer_task(row)
            out = normalize_output(row.get("output"))
            leaves = leaf_labels(maybe_load_json(row.get("output"))) or [out]
            task_counts[task] += 1
            exact_counts[task][out] += 1
            offsets_by_task[task].append(offset)
            offsets_by_exact[task, out].append(offset)
            for lab in leaves:
                leaf_counts[task][lab] += 1
    known_counts = {t: task_counts[t] for t in TASK_ORDER if task_counts[t] > 0}
    max_task = max(known_counts.values()) if known_counts else 0
    target_by_task: dict[str, int] = {}
    base_target = max(args.min_task_target, int(round(max_task * args.target_task_fraction)))
    for task in TASK_ORDER:
        n = task_counts[task]
        if n <= 0:
            target_by_task[task] = 0
            continue
        sqrt_target = int(round(math.sqrt(n * max_task)))
        dynamic_target = max(base_target, sqrt_target)
        dynamic_target = min(max_task, dynamic_target, int(round(n * args.task_repeat_cap)))
        if n >= base_target:
            target_by_task[task] = n
        else:
            target_by_task[task] = max(n, dynamic_target)
    selected_offsets: list[int] = []
    per_task_after: Counter[str] = Counter()
    per_exact_after: dict[str, Counter[str]] = defaultdict(Counter)
    selection_reason: Counter[str] = Counter()
    print("[BALANCE] selecting offsets", flush=True)
    for task in TASK_ORDER:
        original = offsets_by_task.get(task, [])
        n = len(original)
        if n == 0:
            continue
        selected = list(original)
        target = target_by_task[task]
        exact_c = exact_counts[task]
        if len(exact_c) > 1:
            majority = max(exact_c.values())
            label_floor = int(round(majority * args.label_ratio_floor))
            for label, count in sorted(exact_c.items(), key=lambda x: x[1]):
                desired = min(label_floor, int(round(count * args.label_repeat_cap)))
                if count < desired:
                    need = desired - count
                    pool = offsets_by_exact[task, label]
                    selected.extend(rng.choices(pool, k=need))
                    selection_reason[f"{task}|exact_label_floor|{label}"] += need
        if len(selected) < target:
            need = target - len(selected)
            labels = list(exact_c.keys())
            weights = []
            max_count = max(exact_c.values()) if exact_c else 1
            for label in labels:
                c = exact_c[label]
                w = min(args.label_repeat_cap, math.sqrt(max_count / max(c, 1)))
                weights.append(w)
            for _ in range(need):
                label = rng.choices(labels, weights=weights, k=1)[0]
                selected.append(rng.choice(offsets_by_exact[task, label]))
            selection_reason[f"{task}|task_level_weighted_fill"] += need
        rng.shuffle(selected)
        selected_offsets.extend(selected)
        per_task_after[task] += len(selected)
    rng.shuffle(selected_offsets)
    print(f"[WRITE] {out_path}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with in_path.open("rb") as fin, out_path.open("wb") as fout:
        for i, off in enumerate(selected_offsets, 1):
            if i % 100000 == 0:
                print(f"[WRITE] rows={i:,}/{len(selected_offsets):,}", flush=True)
            fin.seek(off)
            line = fin.readline()
            fout.write(line)
            row = json.loads(line.decode("utf-8"))
            task = infer_task(row)
            out = normalize_output(row.get("output"))
            per_exact_after[task][out] += 1
    report = {
        "input": str(in_path),
        "output": str(out_path),
        "seed": args.seed,
        "total_input_rows": total,
        "bad_lines": bad_lines,
        "total_output_rows": len(selected_offsets),
        "params": {
            "min_task_target": args.min_task_target,
            "target_task_fraction": args.target_task_fraction,
            "task_repeat_cap": args.task_repeat_cap,
            "label_ratio_floor": args.label_ratio_floor,
            "label_repeat_cap": args.label_repeat_cap,
            "base_target": base_target,
            "max_task": max_task,
        },
        "task_counts_before": {t: task_counts[t] for t in TASK_ORDER + ["unknown"]},
        "task_counts_after": {t: per_task_after[t] for t in TASK_ORDER},
        "target_by_task": target_by_task,
        "exact_label_counts_before": {t: dict(exact_counts[t].most_common()) for t in TASK_ORDER},
        "exact_label_counts_after": {t: dict(per_exact_after[t].most_common()) for t in TASK_ORDER},
        "leaf_label_counts_before": {t: dict(leaf_counts[t].most_common()) for t in TASK_ORDER},
        "selection_reason": dict(selection_reason),
        "file_size_bytes": {"input": in_path.stat().st_size, "output": out_path.stat().st_size},
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines: list[str] = []
    lines.append("# Task and label balancing report for train.jsonl")
    lines.append("")
    lines.append(f"- Input file: `{in_path}`")
    lines.append(f"- Output file: `{out_path}`")
    lines.append(f"- Original samples: {total:,}")
    lines.append(f"- Samples after balancing: {len(selected_offsets):,}")
    lines.append(f"- Random seed: {args.seed}")
    lines.append("")
    lines.append("## Processing rules")
    lines.append("")
    lines.append("1. Write a new file while preserving the original `train.jsonl`.")
    lines.append(
        "2. Identify seven tasks from instruction/output, then count task proportions and exact-output label proportions."
    )
    lines.append(
        "3. Retain all samples from large tasks. Oversample smaller tasks towards `sqrt(current task count * largest task count)`, subject to a minimum target and repetition cap; task counts need not be equal."
    )
    lines.append(
        "4. Within each task, oversample exact-output labels. Set minority-class targets relative to the majority class and cap repetition for each label to limit overfitting."
    )
    lines.append(
        "5. Record leaf labels for multilabel tasks, while sampling primarily by exact output to preserve label combinations."
    )
    lines.append("")
    lines.append("## Task distribution")
    lines.append("")
    lines.append("| Task | Original samples | Original proportion | Balanced samples | Balanced proportion |")
    lines.append("|---|---:|---:|---:|---:|")
    for t in TASK_ORDER:
        b = task_counts[t]
        a = per_task_after[t]
        lines.append(
            f"| {t} {TASK_NAMES[t]} | {b:,} | {b / max(total, 1):.2%} | {a:,} | {a / max(len(selected_offsets), 1):.2%} |"
        )
    lines.append("")
    lines.append("## Exact-output label distribution per task before and after balancing")
    for t in TASK_ORDER:
        lines.append("")
        lines.append(f"### {t} {TASK_NAMES[t]}")
        lines.append("")
        labels = sorted(set(exact_counts[t]) | set(per_exact_after[t]), key=lambda x: (-exact_counts[t][x], x))
        lines.append("| Label | Original | Balanced |")
        lines.append("|---|---:|---:|")
        for lab in labels[:60]:
            safe = lab.replace("\n", " ")[:180]
            lines.append(f"| `{safe}` | {exact_counts[t][lab]:,} | {per_exact_after[t][lab]:,} |")
        if len(labels) > 60:
            lines.append(f"| ...See the JSON report for the remaining {len(labels) - 60} label combinations |  |  |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[DONE]")
    print(
        json.dumps(
            {
                "input_rows": total,
                "output_rows": len(selected_offsets),
                "output": str(out_path),
                "report": str(report_path),
                "markdown": str(md_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
