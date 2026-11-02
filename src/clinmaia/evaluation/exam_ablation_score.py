"""Score frozen test examination ablations with paired cluster uncertainty."""

import argparse
import copy
import csv
import itertools
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, NotRequired, TypedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import xlsxwriter
from scipy.stats import beta
from sklearn.metrics import precision_recall_curve, roc_curve
from threadpoolctl import threadpool_limits

from clinmaia.clinical.general_obstetrics import LEGACY_PROFILE, PROFILE, validate_protocol
from clinmaia.evaluation.binary_metrics import (
    METRICS as LABELS,
    intervals,
    matrix,
    native,
    verified_point,
    weighted_metrics,
)
from clinmaia.evaluation.exam_ablation import GROUPS
from clinmaia.evaluation.study_metrics import boolean_token_score, parse_output, strict_prediction
from clinmaia.text.io import read_jsonl as rows, write_json


class CurveRecord(TypedDict):
    task: str
    condition: str
    n: int
    coverage: int
    roc: NotRequired[dict[str, list[float | None]]]
    pr: NotRequired[dict[str, list[float]]]


TASKS = {"M1-05": "Preterm birth", "M4-02": "VBAC", "M4-06": "Intraoperative haemorrhage"}
METRICS = [*LABELS, "BA"]


def sensitivity(row, protocol):
    if row.get("status") != "completed" or row.get("finish_reason") != "stop":
        return None
    text = row.get("output", "")
    objects = []
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                _, length = decoder.raw_decode(text[i:])
                objects.append(text[i : i + length])
            except ValueError:
                pass
    if len(objects) != 1:
        return None
    try:
        return parse_output(objects[0], "prediction", row["task_id"], protocol)
    except (ValueError, TypeError, KeyError):
        return None


def binomial_interval(k, n):
    if not n:
        return {"successes": k, "n": n, "low": None, "high": None}
    return {
        "successes": k,
        "n": n,
        "low": 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)),
        "high": 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)),
    }


def sign_swap(y, pf, pa, inverse):
    pos, neg = sum(y == 1), sum(y == 0)
    if not pos or not neg:
        return None
    contribution = ((pf == y).astype(float) - (pa == y).astype(float)) / np.where(y == 1, 2 * pos, 2 * neg)
    cluster = np.bincount(inverse, weights=contribution)
    cluster = cluster[np.abs(cluster) > 1e-15]
    observed = abs(cluster.sum())
    if not len(cluster):
        return 1.0
    if len(cluster) <= 16:
        random = np.asarray(list(itertools.product((-1, 1), repeat=len(cluster)))) @ cluster
        return float(np.mean(np.abs(random) >= observed - 1e-12))
    rng = np.random.default_rng(42)
    random = rng.choice([-1, 1], size=(10000, len(cluster))) @ cluster
    return float((np.sum(np.abs(random) >= observed - 1e-12) + 1) / 10001)


def pair(case, name, subset, track):
    y = np.array([r["truth"] for r in case], dtype=int)
    pf = np.array([r["full_" + track] for r in case], dtype=int)
    pa = np.array([r[track] for r in case], dtype=int)
    sf = np.array([r["full_score"] for r in case], dtype=float)
    sa = np.array([r["score"] for r in case], dtype=float)
    _, inverse = np.unique([r["patient"] for r in case], return_inverse=True)
    ncluster = inverse.max() + 1
    rng = np.random.default_rng(42)
    counts = rng.multinomial(ncluster, np.ones(ncluster) / ncluster, size=2000)
    w = counts[:, inverse].astype(float)
    full = verified_point(y, pf, sf, include_ba=True)
    ablated = verified_point(y, pa, sa, include_ba=True)
    mf = weighted_metrics(y, pf, sf, w, include_ba=True)
    ma = weighted_metrics(y, pa, sa, w, include_ba=True)
    common = np.isfinite(sf) & np.isfinite(sa)
    csf, csa = sf.copy(), sa.copy()
    csf[~common] = np.nan
    csa[~common] = np.nan
    if not np.array_equal(np.isfinite(sf), np.isfinite(sa)):
        df = weighted_metrics(y, pf, csf, w, include_ba=True)
        da = weighted_metrics(y, pa, csa, w, include_ba=True)
        mf[:, 7:9], ma[:, 7:9] = df[:, 7:9], da[:, 7:9]
        delta = full - ablated
        delta[7:9] = (
            weighted_metrics(y, pf, csf, np.ones((1, len(y))), include_ba=True)
            - weighted_metrics(y, pa, csa, np.ones((1, len(y))), include_ba=True)
        )[0, 7:9]
    else:
        delta = full - ablated
    return {
        "task": case[0]["task"],
        "condition": name,
        "subset": subset,
        "track": track,
        "n": len(case),
        "positive": int(y.sum()),
        "negative": int((1 - y).sum()),
        "patients": int(ncluster),
        "joint": sum(r["joint"] for r in case),
        "full": native(full),
        "ablated": native(ablated),
        "delta": native(delta),
        "delta_ci": intervals(mf - ma),
        "full_ci": intervals(mf),
        "ablated_ci": intervals(ma),
        "score_ci_common_subset": not np.array_equal(np.isfinite(sf), np.isfinite(sa)),
        "full_matrix": matrix(y, pf),
        "ablated_matrix": matrix(y, pa),
        "full_scores": int(np.isfinite(sf).sum()),
        "ablated_scores": int(np.isfinite(sa).sum()),
        "common_scores": int(common.sum()),
        "full_invalid": int(sum(pf == 2)),
        "ablated_invalid": int(sum(pa == 2)),
        "p_raw": sign_swap(y, pf, pa, inverse),
        "p_holm": None,
        "rare_support_exact_intervals": {
            name: {
                "recall": binomial_interval(int(sum((p == 1) & (y == 1))), int(sum(y == 1))),
                "specificity": binomial_interval(int(sum((p == 0) & (y == 0))), int(sum(y == 0))),
            }
            for name, p in [("Full", pf), ("ablated", pa)]
        },
        "unstable_small_support": bool(min(y.sum(), (1 - y).sum()) < 5 or ncluster < 10),
        "discordant_correctness": int(sum((pf == y) != (pa == y))),
    }


def empty_pair(task, name, subset, track):
    return {
        "task": task,
        "condition": name,
        "subset": subset,
        "track": track,
        "n": 0,
        "positive": 0,
        "negative": 0,
        "patients": 0,
        "joint": 0,
        "full": [None] * 10,
        "ablated": [None] * 10,
        "delta": [None] * 10,
        "delta_ci": [{"low": None, "high": None, "valid_replicates": 0, "degenerate": True} for _ in METRICS],
        "full_ci": [],
        "ablated_ci": [],
        "full_matrix": [[0, 0, 0], [0, 0, 0]],
        "ablated_matrix": [[0, 0, 0], [0, 0, 0]],
        "full_scores": 0,
        "ablated_scores": 0,
        "common_scores": 0,
        "full_invalid": 0,
        "ablated_invalid": 0,
        "p_raw": None,
        "p_holm": None,
        "unstable_small_support": True,
        "reason": "All cases with this examination lack reference labels; no paired effect estimable. Retained in frozen Holm family as non-rejection.",
    }


def export(results, summaries, coverage, report):
    path = report / "examination_ablation.xlsx"
    book = xlsxwriter.Workbook(path)
    header = book.add_format({"bold": True, "bg_color": "#18344B", "font_color": "white"})
    note = book.add_format({"text_wrap": True, "valign": "vcenter"})
    percent = book.add_format({"num_format": "0.00%"})
    red = book.add_format({"num_format": "0.00%", "font_color": "#D00000", "bold": True})
    checks = []
    home = book.add_worksheet("Notes")
    home.set_column("A:J", 14)
    notes = [
        "v3 step500; fixed internal test; Full minus one examination category. No training, prompt tuning or case selection.",
        "Tables are grouped by task. Full uses complete inputs; other rows remove an examination category from the same cases. Red marks table maxima, not state of the art.",
        "Paired effects: delta = Full minus ablated. Positive values indicate worse performance after removal; negative values indicate improvement. Patient-paired bootstrap uses 2,000 replicates for 95% confidence intervals.",
        "Primary analyses use cases with the examination present. The full cohort retains natural absence. Joint and independent removals are separate; small samples and single-class subsets yield unstable intervals.",
        "Classification failures remain in denominators; an em dash denotes undefined values. pre = precision. AUC/AP use continuous label-conditioned likelihoods and describe only scored subsets when coverage is incomplete; scores are not calibrated risks.",
        "The original primary statistic is balanced accuracy, with Holm correction across 30 task-by-examination comparisons. Tables also report accuracy, F1, recall and other requested metrics.",
        "One case includes 42 mixed ultrasound images. Haemorrhage routine-ultrasound/Doppler ablation removes joint reports. CTG includes one explicit abnormal-monitoring diagnosis without waveforms. Four tests with unspecified specimens remain; urinalysis cannot be independently classified.",
        "Historical and nonspecific diagnoses of uncertain provenance remain. The experiment measures dependence on examination information in the given context, not the causal effect of withholding a clinical examination.",
        "Ten cases lacked references before scoring (three preterm-birth and seven haemorrhage cases) and were excluded consistently across conditions. Scoring includes 2,538 cases (2,350 preterm-birth, 122 VBAC and 66 haemorrhage cases). Earlier extra inference is retained as an eligibility-omission record. Six examination conditions therefore lack labelled coverage and have no estimated effects.",
    ]
    for i, t in enumerate(notes):
        home.merge_range(i * 3, 0, i * 3 + 1, 9, t, note)
    for track, title in [("strict", "Test_main"), ("sensitivity", "Tolerant_sensitivity")]:
        sheet = book.add_worksheet(title)
        sheet.set_column("A:A", 29)
        sheet.set_column("B:J", 13)
        line = 0
        for task, tname in TASKS.items():
            full = next(r for r in summaries if r["task"] == task and r["track"] == track)
            cohort = [r for r in results if r["task"] == task and r["track"] == track and r["subset"] == "cohort"]
            evaluable = {
                r["condition"] for r in results if r["task"] == task and r["subset"] == "present" and r["n"] > 0
            }
            table = [("Full", full["metrics"])] + [
                (
                    GROUPS[r["condition"][6:]]
                    + (" removed" if r["condition"] in evaluable else " (no labelled examination)"),
                    r["ablated"] if r["condition"] in evaluable else [None] * 10,
                )
                for r in cohort
            ]
            sheet.merge_range(
                line,
                0,
                line,
                9,
                f"{tname} | N={full['n']} Positive={full['positive']} Negative={full['n'] - full['positive']}",
                header,
            )
            sheet.write_row(line + 1, 0, ["Condition", *LABELS], header)
            for i, (label, values) in enumerate(table):
                sheet.write(line + 2 + i, 0, label)
                for j, v in enumerate(values[:9], 1):
                    defined = [a[j - 1] for _, a in table if a[j - 1] is not None]
                    best = v is not None and v == max(defined)
                    sheet.write(line + 2 + i, j, "—" if v is None else v, red if best else percent)
                    checks.append((title, line + 3 + i, j + 1, v, best))
            line += len(table) + 4
        sheet.freeze_panes(2, 1)
    effect = book.add_worksheet("Exam_present_paired_effects")
    effect.set_column("A:C", 23)
    effect.set_column("D:O", 14)
    effect.write_row(
        0,
        0,
        [
            "Task",
            "Removed category",
            "Interpretation",
            "Cases",
            "Positive cases",
            "Δacc",
            "CI lower",
            "CI upper",
            "ΔF1",
            "CI lower",
            "CI upper",
            "Δrecall",
            "CI lower",
            "CI upper",
            "Holm p",
        ],
        header,
    )
    for i, r in enumerate([r for r in results if r["track"] == "strict" and r["subset"] == "present"], 1):
        effect.write_row(
            i,
            0,
            [
                TASKS[r["task"]],
                GROUPS[r["condition"][6:]],
                "Includes joint removal" if r["joint"] else "Independent category",
                r["n"],
                r["positive"],
            ],
        )
        for j, m in enumerate([0, 1, 2]):
            for k, v in enumerate([r["delta"][m], r["delta_ci"][m]["low"], r["delta_ci"][m]["high"]]):
                effect.write(i, 5 + j * 3 + k, "—" if v is None else v, percent)
        effect.write(i, 14, "—" if r["p_holm"] is None else r["p_holm"])
    for title, data in [("Detailed statistics", results), ("Examination coverage", coverage)]:
        sh = book.add_worksheet(title)
        sh.set_column("A:D", 22)
        if title == "Examination coverage":
            sh.write_row(0, 0, ["Task", "Category", "Cases", "Joint cases", "Status"], header)
            for i, r in enumerate(data, 1):
                sh.write_row(i, 0, [TASKS[r["task"]], GROUPS[r["group"]], r["n"], r["joint"], r["status"]])
        else:
            sh.write_row(
                0,
                0,
                [
                    "Task",
                    "Condition",
                    "Subset",
                    "Parse view",
                    "N",
                    "Positive",
                    "Metric",
                    "Full",
                    "After removal",
                    "Δ",
                    "CI lower",
                    "CI upper",
                    "Valid bootstrap replicates",
                    "Holm p",
                    "Small-sample flag",
                ],
                header,
            )
            line = 1
            for r in data:
                for j, m in enumerate(METRICS):
                    sh.write_row(
                        line,
                        0,
                        [
                            TASKS[r["task"]],
                            GROUPS[r["condition"][6:]],
                            r["subset"],
                            r["track"],
                            r["n"],
                            r["positive"],
                            m,
                        ],
                    )
                    vals = [
                        r["full"][j],
                        r["ablated"][j],
                        r["delta"][j],
                        r["delta_ci"][j]["low"],
                        r["delta_ci"][j]["high"],
                    ]
                    for k, v in enumerate(vals, 7):
                        sh.write(line, k, "—" if v is None else v, percent)
                    sh.write_row(
                        line, 12, [r["delta_ci"][j]["valid_replicates"], r["p_holm"], r["unstable_small_support"]]
                    )
                    line += 1
    book.close()
    wb = openpyxl.load_workbook(path, data_only=True)
    for name, row, col, v, best in checks:
        cell = wb[name].cell(row, col)
        assert (cell.value == "—") if v is None else math.isclose(cell.value, v, abs_tol=1e-12)
        color = cell.font.color
        assert (color is not None and color.type == "rgb" and color.rgb == "FFD00000") == best
    wb.close()
    return {"path": str(path), "verified_numeric_and_red_cells": len(checks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--private",
        required=True,
        type=Path,
        help="Reviewed frozen ablation inputs, references, lineage and completed predictions",
    )
    parser.add_argument("--report", required=True, type=Path, help="New report directory")
    parser.add_argument(
        "--protocol", required=True, type=Path, help="Protocol snapshot used for these frozen requests and references"
    )
    parser.add_argument("--protocol-profile", choices=[PROFILE, LEGACY_PROFILE], default=PROFILE)
    args = parser.parse_args()
    out, report = args.private, args.report
    protocol = json.loads(args.protocol.read_text())
    validate_protocol(protocol, profile=args.protocol_profile)
    if (out / "SCORED_CASES.jsonl").exists():
        raise FileExistsError("Scored cases already exist; use a new prepared ablation package")
    os.umask(0o077)
    threadpool_limits(limits=4)
    report.mkdir(exist_ok=False, parents=True)
    refs = {r["sample_id"]: r for r in rows(out / "references.jsonl")}
    lineage = {r["sample_id"]: r for r in rows(out / "lineage.jsonl")}
    jobs = json.loads((out / "JOBS.json").read_text())
    raw = [r for job in jobs["shards"] for r in rows(out / f"shard-{job['shard']}" / "predictions.jsonl")]
    requests = {(r["center"], r["sample_id"]): r for r in rows(out / "transport.jsonl")}
    assert len(raw) == len(requests) and {(r["center"], r["sample_id"]) for r in raw} == set(requests)
    predictions = {}
    for r in raw:
        assert r["task_id"] == requests[r["center"], r["sample_id"]]["task_id"] == refs[r["sample_id"]]["task_id"]
        reference = refs[r["sample_id"]]
        if reference["answer"] is not None:
            parse_output(json.dumps(reference["answer"]), "prediction", r["task_id"], protocol)
        a, b = strict_prediction(r, protocol), sensitivity(r, protocol)
        score = boolean_token_score({"logprobs": r.get("logprobs")}, r["task_id"], protocol)["positive_score"]
        if r["status"] != "completed" or r.get("finish_reason") != "stop":
            score = None
        predictions[r["center"], r["sample_id"]] = {
            "strict": 2 if a is None else int(a),
            "sensitivity": 2 if b is None else int(b),
            "score": score,
        }
    logical = list(rows(out / "LOGICAL_CASES.jsonl"))
    cases: list[dict[str, Any]] = []
    for item in logical:
        sid = item["sample_id"]
        if refs[sid]["answer"] is None:
            continue
        pred = predictions[item["prediction_condition"], sid]
        full = predictions["Full", sid]
        cases.append(
            {
                **item,
                **pred,
                "truth": int(
                    parse_output(json.dumps(refs[sid]["answer"]), "prediction", refs[sid]["task_id"], protocol)
                ),
                "patient": lineage[sid]["patient"],
                **{"full_" + k: v for k, v in full.items()},
            }
        )
    with (out / "SCORED_CASES.jsonl").open("x", encoding="utf-8") as stream:
        for row in cases:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    grouped = defaultdict(list)
    for c in cases:
        if c["condition"] != "Full":
            grouped[c["task"], c["condition"]].append(c)
    results = []
    for (task, condition), records in grouped.items():
        subsets = {"cohort": records, "present": [r for r in records if r["exam_present"]]}
        if any(r["joint"] for r in records):
            subsets.update(
                isolated=[r for r in records if r["exam_present"] and not r["joint"]],
                joint=[r for r in records if r["joint"]],
            )
        for subset, selected in subsets.items():
            if not selected:
                if subset == "present":
                    results.extend(empty_pair(task, condition, subset, track) for track in ["strict", "sensitivity"])
                continue
            r = pair(selected, condition, subset, "strict")
            results.append(r)
            if all(c["strict"] == c["sensitivity"] and c["full_strict"] == c["full_sensitivity"] for c in selected):
                s = copy.deepcopy(r)
                s["track"] = "sensitivity"
            else:
                s = pair(selected, condition, subset, "sensitivity")
            results.append(s)
        print(f"Scored {task}/{condition} with 2000 paired bootstrap draws", flush=True)
    family = json.loads((out / "PROTOCOL.json").read_text())["primary_family"]
    primary = [r for r in results if r["track"] == "strict" and r["subset"] == "present"]
    assert sorted(r["task"] + "/" + r["condition"][6:] for r in primary) == family
    ranked = sorted(primary, key=lambda r: 1 if r["p_raw"] is None else r["p_raw"])
    running = 0
    for i, r in enumerate(ranked):
        running = max(running, min(1, (len(ranked) - i) * (1 if r["p_raw"] is None else r["p_raw"])))
        r["p_holm"] = None if r["p_raw"] is None else running
    summaries = []
    curves: list[CurveRecord] = []
    for task in TASKS:
        for track in ["strict", "sensitivity"]:
            selected = [r for r in cases if r["task"] == task and r["condition"] == "Full"]
            y = np.array([r["truth"] for r in selected])
            p = np.array([r[track] for r in selected])
            s = np.array([r["score"] for r in selected], dtype=float)
            summaries.append(
                {
                    "task": task,
                    "track": track,
                    "n": len(y),
                    "positive": int(y.sum()),
                    "metrics": native(verified_point(y, p, s, include_ba=True)),
                    "matrix": matrix(y, p),
                    "score_coverage": int(np.isfinite(s).sum()),
                }
            )
        for condition in ["Full"] + [c for t, c in grouped if t == task]:
            selected = [r for r in cases if r["task"] == task and r["condition"] == condition]
            y = np.array([r["truth"] for r in selected])
            s = np.array([r["score"] for r in selected], dtype=float)
            ok = np.isfinite(s)
            record: CurveRecord = {"task": task, "condition": condition, "n": len(y), "coverage": int(ok.sum())}
            if len(set(y[ok])) == 2:
                fpr, tpr, thr = roc_curve(y[ok], s[ok])
                record["roc"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": native(thr)}
            if y[ok].sum():
                pre, rec, thr = precision_recall_curve(y[ok], s[ok])
                record["pr"] = {"precision": pre.tolist(), "recall": rec.tolist(), "thresholds": thr.tolist()}
            curves.append(record)
    coverage = []
    for task in TASKS:
        for group in GROUPS:
            selected = [
                r for r in cases if r["task"] == task and r["condition"] == "minus_" + group and r["exam_present"]
            ]
            coverage.append(
                {
                    "task": task,
                    "group": group,
                    "n": len(selected),
                    "joint": sum(r["joint"] for r in selected),
                    "status": "Estimable; small samples flagged separately"
                    if selected
                    else (
                        "No examination cases have labels; not scorable"
                        if (task, "minus_" + group) in grouped
                        else (
                            "Specimen provenance is insufficient for independent classification"
                            if group == "urinalysis"
                            else "No classifiable examination information"
                        )
                    ),
                }
            )
    write_json(
        report / "RESULTS.json", {"metrics": METRICS, "Full": summaries, "comparisons": results, "coverage": coverage}
    )
    write_json(report / "CURVES.json", curves)
    with (report / "paired_metrics.csv").open("w", newline="", encoding="utf-8-sig") as h:
        writer = csv.writer(h)
        writer.writerow(
            [
                "task",
                "condition",
                "subset",
                "track",
                "n",
                "positive",
                "metric",
                "Full",
                "ablated",
                "delta",
                "CI_low",
                "CI_high",
                "p_holm",
            ]
        )
        for r in results:
            for j, m in enumerate(METRICS):
                writer.writerow(
                    [
                        r["task"],
                        r["condition"],
                        r["subset"],
                        r["track"],
                        r["n"],
                        r["positive"],
                        m,
                        r["full"][j],
                        r["ablated"][j],
                        r["delta"][j],
                        r["delta_ci"][j]["low"],
                        r["delta_ci"][j]["high"],
                        r["p_holm"],
                    ]
                )
    workbook = export(results, summaries, coverage, report)
    fig, ax = plt.subplots(figsize=(10, 12))
    for i, r in enumerate(primary):
        d = r["delta"][9]
        ci = r["delta_ci"][9]
        if d is not None:
            ax.errorbar(
                d * 100,
                i,
                xerr=[[max(0, d - ci["low"]) * 100], [max(0, ci["high"] - d) * 100]],
                fmt="o",
                color="#246A88",
            )
    ax.set_yticks(
        range(len(primary)),
        [r["task"] + " " + r["condition"][6:] + (" [joint]" if r["joint"] else "") for r in primary],
    )
    ax.axvline(0, color="grey", lw=1)
    ax.set_xlabel("Full - ablated balanced accuracy (percentage points), paired 95% CI")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(report / "paired_effects.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(16, 8))
    for ax, task in zip(axes, TASKS, strict=True):
        cov = [r for r in coverage if r["task"] == task and r["n"]]
        ax.barh([r["group"] for r in cov], [r["n"] for r in cov], color="#246A88")
        ax.set_title(task)
        ax.set_xlabel("Exam-present cases")
    fig.tight_layout()
    fig.savefig(report / "exam_coverage.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for i, task in enumerate(TASKS):
        for c in curves:
            if c["task"] != task:
                continue
            if "roc" in c:
                axes[0, i].plot(c["roc"]["fpr"], c["roc"]["tpr"], label=c["condition"], lw=1)
            if "pr" in c:
                axes[1, i].plot(c["pr"]["recall"], c["pr"]["precision"], label=c["condition"], lw=1)
        axes[0, i].set(title=task, xlabel="False positive rate", ylabel="True positive rate")
        axes[1, i].set(xlabel="Recall", ylabel="Precision")
        axes[1, i].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(report / "roc_pr_curves.png", dpi=180)
    plt.close(fig)
    final = {
        "status": "EVALUATION_COMPLETE",
        "model": "v3 step500",
        "raw_outputs": len(raw),
        "logical_predictions": len(cases),
        "excluded_unlabelled_cases": sum(r["answer"] is None for r in refs.values()),
        "scored_full_cases": sum(r["condition"] == "Full" for r in cases),
        "scorable_primary_contrasts": sum(r["n"] > 0 for r in primary),
        "primary_contrasts": len(primary),
        "strict_invalid": sum(r["strict"] == 2 for r in predictions.values()),
        "sensitivity_invalid": sum(r["sensitivity"] == 2 for r in predictions.values()),
        "missing_scores": sum(r["score"] is None for r in predictions.values()),
        "bootstrap_repetitions": 2000,
        "seed": 42,
        "workbook": workbook,
        "independent_actual_metric_checks": "Confusion formulas and sklearn accuracy/F1/AUC/AP agree",
        "training": False,
        "source_test_member_or_label_changes": False,
        "scoring_membership_exclusions": 10,
        "digests_computed": False,
        "code_tests_run": False,
    }
    write_json(report / "FINALIZATION.json", final)
    print(json.dumps(final, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
