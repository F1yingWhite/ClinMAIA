"""Export completed three-task assessments with explicit source configuration."""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from clinmaia.evaluation.three_task_results import (
    FIELDS,
    METRICS,
    ExportConfig,
    file_state,
    load_results,
    require,
    save_json,
)
from clinmaia.evaluation.three_task_workbook import render_workbook


def export_results(config: ExportConfig, output_name: str | None = None) -> dict:
    """Write a new result package, leaving every input and prior delivery intact."""
    options = config.value
    name = output_name or options["output"]["name"]
    require(name not in ("", ".", "..") and Path(name).name == name, "Output name must be one dedicated directory")
    report = config.resolve(options["output"]["report_root"]) / name
    private = config.resolve(options["output"]["protected_root"]) / name
    require(report.resolve() != private.resolve(), "Report and protected output directories must differ")
    require(
        not report.exists() and not private.exists(),
        "Export requires independent new directories; existing outputs are never overwritten",
    )
    bundle = load_results(config)
    for source_path in bundle.reader.states:
        require(
            not Path(source_path).is_relative_to(report.resolve())
            and not Path(source_path).is_relative_to(private.resolve()),
            "Output cannot contain a configured input source",
        )
    os.umask(0o077)
    report.mkdir(parents=True)
    private.mkdir(parents=True)
    workbook, display_audit = render_workbook(bundle, report, private)
    with (report / "all_metrics_ci.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(bundle.long_rows)
    save_json(
        private / "RESULTS.json",
        {
            "schema_version": "three_task_export_v1",
            "internal": bundle.internal,
            "external": bundle.external,
            "external_common_scores": bundle.common,
            "status": bundle.status,
        },
    )
    save_json(
        report / "PROTOCOL.json",
        {
            "schema_version": "three_task_export_v1",
            "configuration": str(config.path),
            "label_contracts": options["label_contracts"],
            "original_source_label_contracts": {
                source["id"]: source.get("label_contracts", options["label_contracts"]) for source in options["sources"]
            },
            "internal_models": options["model_orders"]["internal"],
            "external_models": options["model_orders"]["external"],
            "model": options["own_model"],
            "metrics": METRICS,
            "bootstrap": options["bootstrap"],
            "display_support": options["display_support"],
            "source_metric_and_bootstrap_values_recomputed": False,
            "classification_failures_retained": True,
            "no_model_or_member_selection": True,
            "sources": bundle.source_manifests,
        },
    )
    # Keep source CSVs as explicit read-only references. Never hardlink, rewrite
    # or alter the four immutable CSVs from a prior delivered workbook.
    manifest = {
        "status": "PASS_READONLY_THREE_TASK_RESULT_SOURCE_BINDINGS",
        "sources": bundle.source_manifests,
        "source_file_states": bundle.reader.states,
        "csv_linking_or_rewriting_performed": False,
        "digests_computed": False,
    }
    save_json(report / "SOURCE_FILES.json", manifest)
    lines = [
        "# Three-task results export",
        "",
        f"[{workbook.name}]({workbook.name}) is derived from explicitly configured completed results; original sources and existing deliverables are preserved.",
        "The nine metrics, percentile 95% CIs from 1,000 patient bootstrap replicates, and full-population classification-failure denominators follow the actual sources.",
        "Classification groups and actual score subsets each require N >= 30 and at least five positive and five negative cases. A dagger denotes results conditional on cases with computable scores.",
        "An empty common-score intersection across the complete model set is reported explicitly. Exact unrounded maxima and ties are shown in bold red in the main table.",
        "This export preserves completed inference, bootstrap samples, versions and case membership. Source CSVs remain at their original paths without copies or hard links.",
        "",
    ]
    for source in bundle.source_manifests:
        lines.append(
            f"- {source['id']}：RESULTS={source['result_path']}; metric CIs={source['metrics_csv']}; bootstrap replicates={source['bootstrap_csv']}。"
        )
    lines += [
        "",
        "SOURCE_FILES.json records actual file state and provenance; PROTOCOL.json records model order, label fields and thresholds.",
        "",
    ]
    (report / "README.md").write_text("\n".join(lines), encoding="utf-8")
    bundle.reader.check()
    audit = {
        "status": "PASS_THREE_TASK_RESULT_EXPORT_AND_ACTUAL_WORKBOOK_READBACK",
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "configuration": str(config.path),
        "report": str(report),
        "protected": str(private),
        "workbook": str(workbook),
        "workbook_state": file_state(workbook),
        "source_result_rows": len(bundle.internal) + len(bundle.external) + len(bundle.common),
        "source_point_CI_csv_rows_verified": len(bundle.long_rows),
        "source_files_unchanged": True,
        "source_csvs_rewritten_or_hardlinked": False,
        "members_or_models_selected": False,
        "bootstrap_recomputed": False,
        "digests_computed": False,
        **display_audit,
    }
    save_json(report / "AUDIT.json", audit)
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, required=True, help="Explicit completed-result source and display contract"
    )
    parser.add_argument("--output-name", help="Dedicated new output directory name")
    args = parser.parse_args(argv)
    audit = export_results(ExportConfig.load(args.config), args.output_name)
    print(json.dumps(audit, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
