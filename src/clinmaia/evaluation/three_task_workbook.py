"""Render three-task results with the comparison workbook's maximum and CI formatting."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import openpyxl
import xlsxwriter

from clinmaia.evaluation.three_task_results import (
    FIELDS,
    METRICS,
    ResultsBundle,
    displayed,
    external_score_display_view,
    internal_available_view,
    require,
    save_json,
)


def render_workbook(bundle: ResultsBundle, report: Path, private: Path):
    """Render the mature result layout using only configured, completed sources."""
    config = bundle.config
    options = config.value
    internal, external, common = bundle.internal, bundle.external, bundle.common
    long_rows, status = list(bundle.long_rows), bundle.status
    for record in internal_available_view(internal, config):
        if record["scope"] == "classifications_with_available_scores":
            for metric in METRICS[7:]:
                long_rows.append(
                    {
                        **{field: record[field] for field in FIELDS if field in record},
                        "metric": metric,
                        "point": record["metrics"][metric],
                        **record["ci"][metric],
                    }
                )
    task_names, external_centers = config.tasks, options["centers"]["external"]
    source_names = {**options["centers"]["internal"], **external_centers}
    own_model = options["own_model"]
    internal_order, external_order = options["model_orders"]["internal"], options["model_orders"]["external"]
    labels = options["model_labels"]
    admitted = config.admitted
    show_available_internal_auc = True
    path = report / options["output"]["filename"]
    book = xlsxwriter.Workbook(path)
    base = {
        "font_name": "Aptos",
        "font_size": 10,
        "align": "center",
        "valign": "vcenter",
        "text_wrap": True,
        "border": 1,
        "border_color": "#D6E1E8",
    }
    header = book.add_format({**base, "bold": True, "bg_color": "#18344B", "font_color": "white"})
    title = book.add_format({**base, "bold": True, "bg_color": "#DCEAF2", "font_size": 12})
    note = book.add_format({"font_name": "Aptos", "text_wrap": True, "valign": "top", "font_size": 11})
    formats = {
        (own, best): book.add_format(
            {
                **base,
                "bg_color": "#EAF3FA" if own else "white",
                "bold": best,
                "font_color": "#B42318" if best else "#172C3C",
            }
        )
        for own in (False, True)
        for best in (False, True)
    }
    checks = []
    intro = book.add_worksheet("Readme")
    intro.set_column(0, 0, 142)
    contract = options["label_contracts"]["M4-06"]
    threshold = f"{contract['comparison']}{contract['threshold_mL']} mL"
    notes = [
        "Three tasks: " + ", ".join(f"{task} {title}" for task, title in task_names.items()) + ".",
        f"{len(internal_order)} internal models and {len(external_order)} external models; sources and model order are configured explicitly, with all nine metrics using paired classifications and scores from the same run.",
        "Strict classification failures remain in the full-case denominator. Unknown labels are not converted to negatives; all seven classification metrics use the full population rather than valid responses only.",
        "Display thresholds: N >= 30 and at least five positive and five negative cases. Each classification group, actual score subset and common-score intersection is checked independently.",
        "Each cell shows a point estimate and percentile 95% CI from 1,000 patient-cluster bootstrap replicates within the same source. Models in the same group share the original frozen resampling matrix. Samples and members are preserved.",
        "Exact unrounded column maxima and ties are shown in bold red among configured models. Highlighting does not establish a field-wide state of the art.",
        "Metrics: accuracy, positive-class F1, recall, precision, macro F1, micro F1, weighted F1, ROC AUC and PR AP. AP means average precision.",
        "AUC/AP use actual continuous scores. Full-population AUC/AP are blank when scores are missing. A dagger denotes the computable-score subset. Coverage differs; bold text does not imply superiority on identical cases.",
        "AUC/AP are unavailable without eligible continuous scores. The common-score sheet retains the full model set and reports empty intersections or insufficient support without removing models.",
        "An em dash denotes undefined or unsupported values; true zero is shown as 0.0000. Degenerate CIs with a single positive case or AP = 1 with all-positive cases do not establish stable discrimination.",
        f"M4-06 explicit label field={contract['field']}; threshold={threshold}. Existing results must not be relabelled as a new target definition through configuration.",
        "Appendices and manifests retain score coverage, invalid outputs, support, valid CI replicate counts and original sources. This export preserves versions, cases and model selection.",
    ] + list(options.get("notes", {}).get("intro", []))
    failure_groups: dict[str, list[dict[str, Any]]] = {}
    for record in internal:
        if record["center"] == "pooled" and record["scope"] == "full_source" and record["score_rows"] == 0:
            failure_groups.setdefault(record["model"], []).append(record)
    for model, records in failure_groups.items():
        total = sum(record["rows"] for record in records)
        invalid = sum(record["invalid_outputs"] for record in records)
        notes.append(
            f"{labels[model]}: {invalid} invalid strict classifications among {total} task records; failures remain in the full denominator. No eligible continuous scores are available, so AUC/AP cannot be computed for the listed tasks."
        )
    for i, text in enumerate(notes):
        intro.write(i, 0, text, note)
        intro.set_row(i, 44)
    external_view = external_score_display_view(external, config)

    def cell(sheet, row, col, result, metric, best):
        ci = result["ci"][metric]
        text = displayed(result["metrics"][metric], ci)
        if (
            metric in METRICS[7:]
            and result["scope"] in ("full_source", "classifications_with_available_scores")
            and (result["cohort"] == "external" or show_available_internal_auc)
            and result["score_rows"] != result["rows"]
        ):
            text += "†"
        sheet.write(row, col, text, formats[result["model"] == own_model, best])
        subset_note = ""
        if metric in METRICS[7:] and "score_subset_positive" in result:
            subset_note = f"; AUC/AP score-subset positive/negative={result['score_subset_positive']}/{result['score_subset_negative']}"
            if result.get("score_subset_display_omitted"):
                subset_note += "; below N >= 30 and five cases per class; subset scores are omitted from display and main-table ranking, with original values and CIs retained in the appendix"
        if metric in METRICS[7:] and show_available_internal_auc and result["cohort"] == "internal_test":
            subset_note += "; scores are checked independently against frozen evidence rules; strict classification failures remain in the full-case denominator"
        sheet.write_comment(
            row,
            col,
            f"Main-table point estimate={result['metrics'][metric]}; 95% CI={ci['low']} to {ci['high']}; valid bootstrap replicates={ci['valid_replicates']}/1000; degenerate={ci['degenerate']}; N={result['rows']}; positive/negative={result['positive']}/{result['negative']}; patients={result['patients']}; invalid classifications={result['invalid_outputs']}; scores={result['score_rows']}/{result['rows']}{subset_note}; scope={result['scope']}; version={result['version']}.",
        )
        checks.append({"sheet": sheet.name, "row": row + 1, "column": col + 1, "value": text, "bold": best})

    def model_matrix(name, title_text, values, models, context, empty=None):
        sheet = book.add_worksheet(name)
        tasks = [t for t in task_names if any(r["task"] == t for r in values)]
        width = 1 + 9 * len(tasks) if tasks else 10
        sheet.set_column(0, 0, 38)
        sheet.set_column(1, width - 1, 24)
        sheet.merge_range(0, 0, 0, width - 1, title_text, title)
        sheet.merge_range(1, 0, 1, width - 1, context, note)
        sheet.set_row(0, 28)
        sheet.set_row(1, 48)
        lookup = {(r["task"], r["model"]): r for r in values}
        require(
            len(lookup) == len(values),
            "Ambiguous matrix task/model inputs; exporter cannot choose a version or source",
        )
        if tasks:
            sheet.merge_range(2, 0, 3, 0, "Model", header)
            for ti, task in enumerate(tasks):
                start = 1 + 9 * ti
                first = lookup[task, own_model]
                sheet.merge_range(
                    2,
                    start,
                    2,
                    start + 8,
                    f"{task} {task_names[task]}\nN={first['rows']}; positive/negative={first['positive']}/{first['negative']}; patients={first['patients']}",
                    header,
                )
                sheet.write_row(3, start, METRICS, header)
                for mi, model in enumerate(models):
                    r = lookup[task, model]
                    for j, metric in enumerate(METRICS):
                        options = [lookup[task, m]["metrics"][metric] for m in models]
                        maximum = max((v for v in options if v is not None), default=None)
                        best = r["metrics"][metric] is not None and r["metrics"][metric] == maximum
                        cell(sheet, 4 + mi, start + j, r, metric, best)
            for mi, model in enumerate(models):
                sheet.write(4 + mi, 0, labels[model], formats[model == own_model, False])
                sheet.set_row(4 + mi, 44)
            sheet.set_row(2, 48)
        if empty:
            offset = 5 + len(models) if tasks else 3
            for i, text in enumerate(empty):
                sheet.merge_range(offset + i, 0, offset + i, width - 1, text, note)
                sheet.set_row(offset + i, 42)
        sheet.freeze_panes(4, 1)
        sheet.set_landscape()
        sheet.fit_to_pages(1, 1)
        sheet.repeat_rows(0, 3)

    internal_full = (
        internal_available_view(internal, config)
        if show_available_internal_auc
        else [r for r in internal if r["scope"] == "full_source"]
    )
    internal_main = [r for r in internal_full if r["center"] == "pooled"]
    model_matrix(
        "Internal test",
        f"Internal test | three tasks | {len(internal_order)} models",
        internal_main,
        internal_order,
        options.get("notes", {}).get(
            "internal_context",
            "Completed results with paired classifications and continuous scores from the same run. A dagger denotes computable-score subsets; classification retains the full-case denominator.",
        ),
    )
    versions = options.get("external_versions") or [
        {"id": version, "suffix": {"light": "Processed", "full": "Original full population"}.get(version, version)}
        for version in dict.fromkeys(record["version"] for record in external)
    ]
    for version_spec in versions:
        version, suffix = version_spec["id"], version_spec["suffix"]
        for center, name in external_centers.items():
            selected = [r for r in external_view if r["version"] == version and r["center"] == center and admitted(r)]
            tasks = {r["task"] for r in selected}
            empty = [
                f"{s['task']}: {s['reason']} (Original full population N={s['full_rows']}, positive/negative={s['full_positive']}/{s['full_negative']})"
                for s in status
                if s["center"] == center and s["task"] not in tasks
            ]
            model_matrix(
                name + "_" + suffix,
                name + " | " + suffix,
                selected,
                external_order,
                options.get("notes", {})
                .get("external_context", {})
                .get(
                    version,
                    "Uses completed source results. A dagger denotes the computable-score subset; original members and classification-failure denominators are retained.",
                ),
                empty,
            )

    def table(name, columns, rows, widths=None):
        sheet = book.add_worksheet(name)
        sheet.write_row(0, 0, columns, header)
        for i, row in enumerate(rows, 1):
            sheet.write_row(i, 0, row)
        sheet.freeze_panes(1, 0)
        sheet.autofilter(0, 0, len(rows), len(columns) - 1)
        sheet.set_column(0, len(columns) - 1, 20)
        for col, width in (widths or {}).items():
            sheet.set_column(col, col, width)
        return sheet

    main = internal_main + [r for r in external_view if admitted(r)]
    own = [r for r in main if r["model"] == own_model]
    summary = table(
        "ClinMAIA summary",
        ["Scope", "Version", "Centre", "Task", "N", "Positive", "Negative", *METRICS],
        [],
        {0: 22, 1: 23, 7: 24, 8: 24, 9: 24, 10: 24, 11: 24, 12: 24, 13: 24, 14: 24, 15: 24},
    )
    for i, r in enumerate(own, 1):
        summary.write_row(
            i,
            0,
            [r["cohort"], r["version"], source_names[r["center"]], r["task"], r["rows"], r["positive"], r["negative"]],
        )
        for j, metric in enumerate(METRICS, 7):
            peers = [p for p in main if all(p[f] == r[f] for f in ("cohort", "version", "center", "task"))]
            maximum = max((p["metrics"][metric] for p in peers if p["metrics"][metric] is not None), default=None)
            cell(summary, i, j, r, metric, r["metrics"][metric] is not None and r["metrics"][metric] == maximum)
        summary.set_row(i, 44)
    summary.autofilter(0, 0, len(own), 15)
    table(
        "All-centre task status",
        [
            "Centre",
            "Task",
            "Original full population N",
            "Original positives",
            "Original negatives",
            "ProcessedN",
            "Processed positives",
            "Processed negatives",
            "Removed N",
            "Removed proportion",
            "Processing or missingness reason",
            "Historical scope status",
        ],
        [
            [
                source_names[s["center"]],
                s["task"],
                *[
                    s[f]
                    for f in (
                        "full_rows",
                        "full_positive",
                        "full_negative",
                        "processed_rows",
                        "processed_positive",
                        "processed_negative",
                        "removed_rows",
                        "removed_fraction",
                        "reason",
                        "original_scope_status",
                    )
                ],
            ]
            for s in status
        ],
        {10: 100, 11: 40},
    )
    common_sheet = book.add_worksheet("Common-score AUC_AP")
    common_sheet.set_column(0, 0, 38)
    common_sheet.set_column(1, 2, 28)
    row = 0
    if show_available_internal_auc:
        for task in task_names:
            task_sources = [
                r for r in internal if r["center"] == "pooled" and r["task"] == task and r["scope"] == "full_source"
            ]
            if any(r["score_rows"] == 0 for r in task_sources):
                zero_models = ", ".join(labels[r["model"]] for r in task_sources if r["score_rows"] == 0)
                common_sheet.merge_range(
                    row,
                    0,
                    row,
                    2,
                    f"Internal test | {task} | Empty common-score intersection across all {len(task_sources)} models\nN=0, positive/negative=0/0; AUC/AP unavailable; Models without eligible scores: {zero_models}; The complete model set is retained",
                    note,
                )
                common_sheet.set_row(row, 60)
                row += 2
    score_groups = defaultdict(list)
    for r in internal:
        if r["center"] == "pooled" and r["scope"] != "full_source":
            score_groups[(r["cohort"], r["version"], r["center"], r["task"], r["scope"])].append(r)
    for r in common:
        full = next(s for s in status if (s["center"], s["task"]) == (r["center"], r["task"]))
        if full["full_rows"] >= 30 and min(full["full_positive"], full["full_negative"]) >= 5:
            score_groups[(r["cohort"], r["version"], r["center"], r["task"], r["scope"])].append(r)
    for key, group in score_groups.items():
        first = group[0]
        class_note = ""
        if not first["rows"]:
            class_note = "; empty common-score intersection; AUC/AP unavailable"
        elif not first["positive"]:
            class_note = "; negative cases only; AUC/AP unavailable"
        elif not first["negative"]:
            class_note = "; positive cases only; AUC unavailable and AP=1 does not imply discrimination"
        if not admitted(first):
            common_sheet.merge_range(
                row,
                0,
                row,
                2,
                f"{source_names[key[2]]} | {key[1]} | {key[3]} | {key[4]}\nN={first['rows']}, positive/negative={first['positive']}/{first['negative']}; display threshold not met; original AUC/AP and CIs are retained only in the metrics appendix{class_note}",
                note,
            )
            common_sheet.set_row(row, 60)
            row += 2
            continue
        common_sheet.merge_range(
            row,
            0,
            row,
            2,
            f"{source_names[key[2]]} | {key[1]} | {key[3]} | {key[4]}\nN={first['rows']}, positive/negative={first['positive']}/{first['negative']}; comparisons apply only to this score subset{class_note}",
            header,
        )
        common_sheet.set_row(row, 44)
        common_sheet.write_row(row + 1, 0, ["Model", *METRICS[7:]], header)
        order = [m for m in internal_order if any(r["model"] == m for r in group)]
        for mi, model in enumerate(order):
            result = next(r for r in group if r["model"] == model)
            common_sheet.write(row + 2 + mi, 0, labels[model], formats[model == own_model, False])
            common_sheet.set_row(row + 2 + mi, 44)
            for j, metric in enumerate(METRICS[7:], 1):
                maximum = max((r["metrics"][metric] for r in group if r["metrics"][metric] is not None), default=None)
                cell(
                    common_sheet,
                    row + 2 + mi,
                    j,
                    result,
                    metric,
                    result["metrics"][metric] is not None and result["metrics"][metric] == maximum,
                )
        row += len(order) + 4
    coverage = [
        [
            r["cohort"],
            r["version"],
            source_names[r["center"]],
            r["task"],
            r["model"],
            r["rows"],
            r["positive"],
            r["negative"],
            r["patients"],
            r["invalid_outputs"],
            r["score_rows"],
            r["rows"] - r["score_rows"],
            r["score_rows"] == r["rows"],
            r.get("score_subset_positive", r["positive"] if r["score_rows"] == r["rows"] else None),
            r.get("score_subset_negative", r["negative"] if r["score_rows"] == r["rows"] else None),
            "No eligible continuous scores; AUC/AP unavailable"
            if r["score_rows"] == 0
            else (
                "Insufficient score support; AUC/AP in appendix only"
                if r.get("score_subset_display_omitted")
                else "Displayed according to available score support"
            ),
        ]
        for r in main
    ]
    table(
        "Score and failure coverage",
        [
            "Scope",
            "Version",
            "Centre",
            "Task",
            "Model",
            "N",
            "Positive",
            "Negative",
            "Patients",
            "Invalid classification",
            "Computable-score N",
            "Missing-score N",
            "Full score coverage",
            "Score positives",
            "Score negatives",
            "AUC/AP display status",
        ],
        coverage,
        {4: 32},
    )
    source_rows = []
    for r in internal_full:
        if r["center"] == "pooled" or r["model"] != own_model:
            continue
        source_rows.append(
            [
                source_names[r["center"]],
                r["task"],
                r["rows"],
                r["positive"],
                r["negative"],
                r["patients"],
                "Eligible for display" if admitted(r) else "Insufficient sample; scores omitted",
                *[displayed(r["metrics"][m], r["ci"][m]) if admitted(r) else "—" for m in METRICS],
            ]
        )
    sources = table(
        "Internal-source support",
        ["Internal source", "Task", "N", "Positive", "Negative", "Patients", "Display status", *METRICS],
        source_rows,
    )
    for i in range(1, len(source_rows) + 1):
        sources.set_row(i, 44)
    keys = {(r["cohort"], r["version"], r["center"], r["task"]) for r in main}
    shown_long = [r for r in long_rows if (r["cohort"], r["version"], r["center"], r["task"]) in keys]
    table("Metric values and CIs", FIELDS, [[r.get(f) for f in FIELDS] for r in shown_long], {4: 36, 5: 32})
    book.close()
    reread = openpyxl.load_workbook(path, data_only=True)
    for check in checks:
        actual = reread[check["sheet"]].cell(check["row"], check["column"])
        if actual.value != check["value"] or bool(actual.font.bold) != check["bold"]:
            raise ValueError(f"Workbook value or best mark mismatch: {check}")
        if check["bold"] and actual.font.color.rgb != "FFB42318":
            raise ValueError("Best cell missing red color")
    save_json(private / "WORKBOOK_CELL_EXPECTATIONS.json", checks)
    result = {
        "sheets": reread.sheetnames,
        "display_cells_verified": len(checks),
        "bold_cells": sum(r["bold"] for r in checks),
        "main_internal_models": len(internal_order),
        "main_external_models": len(external_order),
        "status_groups": len(status),
    }
    reread.close()
    bundle.reader.check()
    return path, result
