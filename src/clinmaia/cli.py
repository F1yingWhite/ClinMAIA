"""ClinMAIA command-line interface."""

from __future__ import annotations

import argparse
import importlib
import inspect
import sys
from collections.abc import Sequence

from clinmaia import __version__

COMMANDS: dict[str, tuple[str, str]] = {
    "data.inventory-archives": ("clinmaia.data.archive_inventory", "main"),
    "data.build.webdataset-shards": ("clinmaia.data.builders.webdataset_shards", "main"),
    "train.check-data": ("clinmaia.training.data_checks", "main"),
    "train.lora": ("clinmaia.training.trainer", "main"),
    "train.adaptive-lora": ("clinmaia.training.adaptive_lora", "main"),
    "train.ctg-native": ("clinmaia.ctg.native_training", "main"),
    "train.ctg-mil": ("clinmaia.ctg.mil_training", "main"),
    "train.ctg-apgar-joint": ("clinmaia.ctg.joint_training", "main"),
    "train.ph": ("clinmaia.training.ph.cli", "main"),
    "train.bilirubin-cv": ("clinmaia.training.timeseries.bilirubin_training", "main"),
    "train.moirai": ("clinmaia.training.timeseries.parallel_moirai_history_worker", "main"),
    "text": ("clinmaia.text.cli", "main"),
    "data.build.general-obstetrics": ("clinmaia.data.builders.general_obstetrics", "main"),
    "eval.general-obstetrics": ("clinmaia.evaluation.protocol_inference", "main"),
    "eval.tasks": ("clinmaia.evaluation.engine", "main"),
    "eval.three-task-score": ("clinmaia.evaluation.three_task_score", "main"),
    "eval.export-three-task-results": ("clinmaia.evaluation.export_three_task_results", "main"),
    "eval.protocol-score": ("clinmaia.evaluation.protocol_score", "main"),
    "eval.protocol-worker": ("clinmaia.evaluation.protocol_worker", "main"),
    "eval.external-bootstrap": ("clinmaia.evaluation.external_bootstrap", "main"),
    "eval.exam-ablation": ("clinmaia.evaluation.exam_ablation_score", "main"),
    "eval.preterm-bootstrap": ("clinmaia.evaluation.preterm_patient_bootstrap", "main"),
    "eval.preterm-auroc": ("clinmaia.evaluation.preterm_auroc_export", "main"),
    "analysis.preterm-curves": ("clinmaia.evaluation.preterm_curves", "main"),
    "serve.ctg-media": ("clinmaia.ctg.media_server", "main"),
    "analysis.plot-all-task-results": ("clinmaia.analysis.plot_all_task_results", "main"),
    "analysis.plot-echarts-radar": ("clinmaia.analysis.plot_echarts_radar", "main"),
    "analysis.plot-non-finetuned-ability": ("clinmaia.analysis.plot_non_finetuned_ability", "main"),
    "analysis.plot-quality-targeted-bars": ("clinmaia.analysis.plot_quality_targeted_bars", "main"),
    "agent.serve": ("clinmaia.agent.server", "main"),
    "agent.run": ("clinmaia.agent.runner", "main"),
    "rag.serve": ("clinmaia.rag.server", "main"),
    "rag.chunk": ("clinmaia.rag.chunking", "main"),
    "rag.index": ("clinmaia.rag.indexer", "main"),
    "rag.retrieve": ("clinmaia.rag.retrieve", "main"),
    "inference.serve": ("clinmaia.inference.app", "main"),
}


def print_help() -> None:
    parser = argparse.ArgumentParser(
        prog="clinmaia",
        description="Prepare clinical data, train models, and evaluate frozen cohorts.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--list-commands",
        action="store_true",
        help="List commands and their Python entrypoints",
    )
    parser.add_argument("command", nargs="?", help="Command to run; append --help for its options")
    parser.print_help()
    print("\nCommands:")
    for name in sorted(COMMANDS):
        print(f"  {name}")
    print("\nAppend --help to a command for its options. Configuration templates: cfg/.")


def run_command(command: str, arguments: Sequence[str]) -> int | None:
    module_name, function_name = COMMANDS[command]
    entrypoint = getattr(importlib.import_module(module_name), function_name)
    arguments = list(arguments)
    argv_parameter = inspect.signature(entrypoint).parameters.get("argv")
    original_argv = sys.argv
    try:
        # Nested parsers that do not accept argv read the process arguments.
        sys.argv = [f"clinmaia {command}", *arguments]
        if argv_parameter is None:
            result = entrypoint()
        elif argv_parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
            result = entrypoint(arguments)
        else:
            result = entrypoint(argv=arguments)
    finally:
        sys.argv = original_argv
    return result if isinstance(result, int) else None


def main(argv: Sequence[str] | None = None) -> int | None:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] in {"-h", "--help"}:
        print_help()
        return None
    requested = arguments[0]
    if requested == "--version":
        print(f"clinmaia {__version__}")
        return None
    if requested == "--list-commands":
        for name, (module, function) in sorted(COMMANDS.items()):
            print(f"{name:<45} {module}.{function}")
        return None
    command = requested
    if command not in COMMANDS:
        print(f"Unknown command: {requested}", file=sys.stderr)
        print_help()
        raise SystemExit(2)
    return run_command(command, arguments[1:])


if __name__ == "__main__":
    raise SystemExit(main())
