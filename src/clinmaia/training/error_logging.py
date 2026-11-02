from __future__ import annotations

import faulthandler
import json
import os
import socket
import sys
import time
import traceback
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO


def _environment_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(item) for item in value]
    return repr(value)


def _sample_images(sample: Mapping[str, Any]) -> list[str]:
    paths: list[str] = []
    messages = sample.get("messages")
    if not isinstance(messages, list):
        return paths
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, Mapping):
                continue
            for key in ("image", "image_url", "video"):
                value = item.get(key)
                if isinstance(value, str):
                    paths.append(value)
    return paths


def sample_diagnostics(samples: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    for position, sample in enumerate(samples or []):
        item: dict[str, Any] = {"position": position}
        for key in ("sample_id", "task_key", "variant_id", "source_center", "split"):
            value = sample.get(key)
            if value is not None:
                item[key] = _json_safe(value)
        images = _sample_images(sample)
        if images:
            item["media_paths"] = images
        diagnostics.append(item)
    return diagnostics


def _cuda_diagnostics(torch_module: Any | None) -> dict[str, Any]:
    if torch_module is None:
        return {}
    try:
        if not torch_module.cuda.is_available():
            return {"available": False}
        device = int(torch_module.cuda.current_device())
        free_bytes, total_bytes = torch_module.cuda.mem_get_info(device)
        return {
            "available": True,
            "device": device,
            "device_name": torch_module.cuda.get_device_name(device),
            "allocated_bytes": int(torch_module.cuda.memory_allocated(device)),
            "reserved_bytes": int(torch_module.cuda.memory_reserved(device)),
            "max_allocated_bytes": int(torch_module.cuda.max_memory_allocated(device)),
            "max_reserved_bytes": int(torch_module.cuda.max_memory_reserved(device)),
            "free_bytes": int(free_bytes),
            "total_bytes": int(total_bytes),
        }
    except (RuntimeError, OSError, AttributeError, ValueError) as exc:
        return {"diagnostics_error": f"{type(exc).__name__}: {exc}"}


def record_training_exception(
    output_dir: str | os.PathLike[str],
    exc: BaseException,
    *,
    stage: str,
    context: Mapping[str, Any] | None = None,
    samples: Sequence[Mapping[str, Any]] | None = None,
    torch_module: Any | None = None,
) -> dict[str, Any]:
    rank = _environment_int("RANK", 0)
    timestamp = datetime.now(UTC).astimezone().isoformat()
    formatted_traceback = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    output_path = Path(output_dir)
    journal_path = output_path / f"training_errors_rank{rank}.jsonl"
    latest_path = output_path / f"training_error_latest_rank{rank}.json"
    payload: dict[str, Any] = {
        "schema_version": 1,
        "event_id": uuid.uuid4().hex,
        "timestamp": timestamp,
        "stage": str(stage),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "rank": rank,
        "local_rank": _environment_int("LOCAL_RANK", rank),
        "world_size": _environment_int("WORLD_SIZE", 1),
        "record_file": str(journal_path.resolve()),
        "exception": {
            "module": type(exc).__module__,
            "type": type(exc).__name__,
            "message": str(exc),
            "repr": repr(exc),
            "traceback": formatted_traceback,
        },
        "context": _json_safe(context or {}),
        "samples": sample_diagnostics(samples),
        "cuda": _cuda_diagnostics(torch_module),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    try:
        output_path.mkdir(parents=True, exist_ok=True)
        with journal_path.open("a", encoding="utf-8") as handle:
            handle.write(encoded + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary_path = latest_path.with_name(f".{latest_path.name}.{os.getpid()}.{time.time_ns()}.tmp")
        temporary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary_path.replace(latest_path)
    except OSError as logging_exc:
        print(
            f"[training-error] failed to persist diagnostics: {type(logging_exc).__name__}: {logging_exc}",
            file=sys.stderr,
            flush=True,
        )
    print(
        f"[training-error] stage={stage} rank={rank} event_id={payload['event_id']} "
        f"type={type(exc).__name__} record={journal_path}",
        file=sys.stderr,
        flush=True,
    )
    print(formatted_traceback, file=sys.stderr, flush=True)
    return payload


def exception_summary(payload: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if payload is None:
        return None
    exception = payload.get("exception")
    exception = exception if isinstance(exception, Mapping) else {}
    return {
        "event_id": payload.get("event_id"),
        "rank": payload.get("rank"),
        "stage": payload.get("stage"),
        "record_file": payload.get("record_file"),
        "exception_type": exception.get("type"),
        "exception_message": exception.get("message"),
    }


def format_failure_summaries(summaries: Sequence[Mapping[str, Any] | None]) -> str:
    failures = [summary for summary in summaries if summary]
    if not failures:
        return "no persisted failure record was reported"
    return "; ".join(
        f"rank={item.get('rank')} type={item.get('exception_type')} "
        f"message={item.get('exception_message')!r} record={item.get('record_file')}"
        for item in failures
    )


@contextmanager
def native_fault_log(output_dir: str | os.PathLike[str]) -> Iterator[Path]:
    rank = _environment_int("RANK", 0)
    path = Path(output_dir) / f"faulthandler_rank{rank}.log"
    handle: TextIO | None = None
    enabled_here = False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("a", encoding="utf-8")
        handle.write(
            f"\n[{datetime.now(UTC).astimezone().isoformat()}] faulthandler enabled pid={os.getpid()} rank={rank}\n"
        )
        handle.flush()
        os.fsync(handle.fileno())
        faulthandler.enable(file=handle, all_threads=True)
        enabled_here = True
    except (OSError, RuntimeError, ValueError) as exc:
        print(
            f"[training-error] failed to enable faulthandler: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
    try:
        yield path
    finally:
        if handle is not None:
            if enabled_here and faulthandler.is_enabled():
                faulthandler.disable()
            handle.close()


def batch_trace(message: str) -> None:
    if os.environ.get("CLINMAIA_BATCH_TRACE") == "1":
        print(f"[batch-trace][rank={os.environ.get('RANK', '0')}] {message}", flush=True)
