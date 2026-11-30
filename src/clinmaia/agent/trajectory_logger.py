from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

from .state import MdtCaseState, TrajectoryEvent


def log_trajectory_event(
    state: MdtCaseState,
    *,
    stage: str,
    status: Literal["started", "success", "failed", "skipped"] = "success",
    input_summary: dict[str, Any] | None = None,
    output_summary: dict[str, Any] | None = None,
    latency_ms: int | None = None,
    model_call_ids: list[str] | None = None,
    model_task_result_ids: list[str] | None = None,
    error: str = "",
) -> TrajectoryEvent:
    """Record a normalized trajectory event on the shared state object."""

    return state.add_trajectory_event(
        stage=stage,
        status=status,
        input_summary=input_summary or {},
        output_summary=output_summary or {},
        latency_ms=latency_ms,
        model_call_ids=model_call_ids or [],
        model_task_result_ids=model_task_result_ids or [],
        error=error,
    )


@dataclass
class StageTrace:
    output_summary: dict[str, Any] = field(default_factory=dict)

    def set_output(self, **values: Any) -> None:
        self.output_summary.update(values)


@contextmanager
def trace_stage(
    state: MdtCaseState,
    *,
    stage: str,
    input_summary: dict[str, Any] | None = None,
) -> Iterator[StageTrace]:
    """Time one pipeline stage and record failures without exposing raw inputs."""

    started = time.perf_counter()
    model_call_offset = len(state.model_calls)
    model_task_offset = len(state.model_task_results)
    trace = StageTrace()
    try:
        yield trace
    except BaseException as exc:
        latency_ms = int((time.perf_counter() - started) * 1000)
        model_call_ids = [item.call_id for item in state.model_calls[model_call_offset:]]
        model_task_result_ids = [item.result_id for item in state.model_task_results[model_task_offset:]]
        error = f"{type(exc).__name__}: {str(exc)[:500]}".rstrip()
        log_trajectory_event(
            state,
            stage=stage,
            status="failed",
            input_summary=input_summary,
            output_summary=trace.output_summary,
            latency_ms=latency_ms,
            model_call_ids=model_call_ids,
            model_task_result_ids=model_task_result_ids,
            error=error,
        )
        state.add_error(
            stage=stage,
            severity="warning" if type(exc).__name__ == "CancelledError" else "error",
            message=error,
            exception_type=type(exc).__name__,
            recoverable=type(exc).__name__ == "CancelledError",
        )
        raise
    else:
        latency_ms = int((time.perf_counter() - started) * 1000)
        model_call_ids = [item.call_id for item in state.model_calls[model_call_offset:]]
        model_task_result_ids = [item.result_id for item in state.model_task_results[model_task_offset:]]
        log_trajectory_event(
            state,
            stage=stage,
            status="success",
            input_summary=input_summary,
            output_summary=trace.output_summary,
            latency_ms=latency_ms,
            model_call_ids=model_call_ids,
            model_task_result_ids=model_task_result_ids,
        )


def build_trajectory_summary(state: MdtCaseState) -> dict[str, Any]:
    events = list(state.trajectory)
    model_calls = list(state.model_calls)
    model_tasks = list(state.model_task_results)
    rag_calls = list(state.rag_trace.calls)
    stage_latency_ms: dict[str, int] = {}
    for event in events:
        stage_latency_ms[event.stage] = stage_latency_ms.get(event.stage, 0) + (event.latency_ms or 0)
    return {
        "event_count": len(events),
        "failed_count": sum(1 for event in events if event.status == "failed"),
        "skipped_count": sum(1 for event in events if event.status == "skipped"),
        "error_count": sum(1 for event in events if event.error),
        "stages": [event.stage for event in events],
        "total_latency_ms": sum(event.latency_ms or 0 for event in events),
        "stage_latency_ms": stage_latency_ms,
        "model_call_count": len(model_calls),
        "failed_model_call_count": sum(1 for call in model_calls if call.status == "failed"),
        "prompt_tokens": sum(call.prompt_tokens or 0 for call in model_calls),
        "completion_tokens": sum(call.completion_tokens or 0 for call in model_calls),
        "total_tokens": sum(call.total_tokens or 0 for call in model_calls),
        "model_task_count": len(model_tasks),
        "model_task_status_counts": {
            status: sum(1 for item in model_tasks if item.status == status)
            for status in sorted({item.status for item in model_tasks})
        },
        "model_task_latency_ms": sum(item.latency_ms or 0 for item in model_tasks),
        "rag_call_count": len(rag_calls),
        "rag_latency_ms": sum(int(item.get("latency_ms") or 0) for item in rag_calls),
    }


def finalize_trajectory(state: MdtCaseState) -> dict[str, Any]:
    """Attach a compact trajectory summary for evaluation and debugging."""

    summary = build_trajectory_summary(state)
    state.debug["trajectory_summary"] = summary
    return summary
