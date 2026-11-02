"""Standalone Slurm inference worker; receives frozen inputs without references."""

import argparse
import concurrent.futures
import fcntl
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from clinmaia.clinical.general_obstetrics import load_protocol
from clinmaia.evaluation.study_metrics import boolean_token_score


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def run(config_path):
    config = json.loads(config_path.read_text())
    protocol = load_protocol(config["protocol_profile"])
    workers = int(config["workers"])
    max_inflight = int(config.get("max_inflight", 2 * workers))
    if workers < 1 or max_inflight < 1:
        raise ValueError("workers and max_inflight must be positive")
    out = Path(config["output"])
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "worker.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "COMPLETE.json").exists():
        return
    allocation = os.environ.get("SLURM_JOB_GPUS")
    local_server = config.get("local_server", False)
    external_endpoint = config.get("external_endpoint")
    if (
        not config.get("api")
        and not local_server
        and not external_endpoint
        and (not os.environ.get("SLURM_JOB_ID") or not allocation)
    ):
        raise RuntimeError("Slurm GPU allocation required")
    usage = []
    if not config.get("api") and not local_server and not external_endpoint:
        assert allocation is not None
        import torch

        count = torch.cuda.device_count()
        if count != len(allocation.split(",")):
            raise RuntimeError("CUDA visibility differs from Slurm GPU allocation")
        for index in range(count):
            free, total = torch.cuda.mem_get_info(index)
            usage.append({"visible_index": index, "used_bytes": total - free})
    write(
        out / "ALLOCATION.json",
        {
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "allocated_gpus": allocation,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "usage": usage,
        },
    )
    if any(item["used_bytes"] > 1024**3 for item in usage):
        raise RuntimeError("Allocated GPU already occupied; no process stopped")
    with Path(config["input"]).open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    keys = {(r["center"], r["sample_id"]) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate center/sample")
    for row in rows:
        if [m["role"] for m in row["messages"]] != ["system", "user"]:
            raise ValueError("Reference message rejected")
        if set(row) != {"center", "sample_id", "task_id", "messages"}:
            raise ValueError("Unexpected transported metadata")
        if row["messages"][0]["content"] != protocol["systems"][row["task_id"]]:
            raise ValueError("Transported prompt differs from the selected protocol profile")
    path = out / "predictions.jsonl"
    previous = [json.loads(line) for line in path.open()] if path.exists() else []
    done = {(r["center"], r["sample_id"]) for r in previous}
    if len(done) != len(previous) or not done <= keys:
        raise ValueError("Prior predictions have invalid membership")
    server = None
    try:
        write(out / "STATUS.json", {"status": "LOADING", "total": len(rows)})
        headers = {"Content-Type": "application/json"}
        if config.get("api"):
            from dotenv import dotenv_values

            secrets = dotenv_values(config["env_file"])
            url, api_key = secrets.get("DEEPSEEK_URL"), secrets.get("DEEPSEEK_API")
            if not url or not api_key:
                raise ValueError("env_file requires DEEPSEEK_URL and DEEPSEEK_API")
            endpoint = url.rstrip("/").removesuffix("/chat/completions")
            headers["Authorization"] = "Bearer " + api_key
        elif external_endpoint:
            endpoint = external_endpoint.rstrip("/")
        else:
            with (out / "server.log").open("a") as log:
                server = subprocess.Popen(
                    config["command"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
            endpoint = f"http://127.0.0.1:{config['port']}/v1"
        startup_timeout = config.get("startup_timeout_seconds", 1800)
        for _ in range(max(1, startup_timeout // 5)):
            if server is not None and server.poll() is not None:
                raise RuntimeError("Model service exited during loading; see server.log")
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(endpoint + "/models", headers=headers), timeout=10
                ) as response:
                    names = [r["id"] for r in json.load(response)["data"]]
                if config["served_model"] not in names:
                    raise RuntimeError("Wrong model bound to service port")
                break
            except OSError:
                time.sleep(5)
        else:
            raise RuntimeError(f"Model loading exceeded {startup_timeout} seconds")

        def infer(row):
            request_started = time.monotonic()
            if server is not None and server.poll() is not None:
                raise RuntimeError("Model service died during inference")
            result = {k: row[k] for k in ("center", "sample_id", "task_id")}
            body = {
                "model": config["served_model"],
                "messages": row["messages"],
                "temperature": 0,
                "max_tokens": config.get("max_tokens", 1024),
                "seed": 42,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if config.get("logprobs", False):
                body.update(logprobs=True, top_logprobs=20)
            if config.get("text_only") and any(
                isinstance(m["content"], list) and any(b["type"] == "image_url" for b in m["content"])
                for m in row["messages"]
            ):
                result.update(output="", status="unsupported_image_input", attempts=0)
                result["request_latency_seconds"] = time.monotonic() - request_started
                return result
            request = urllib.request.Request(
                endpoint + "/chat/completions",
                data=json.dumps(body).encode(),
                headers=headers,
            )
            try:
                with urllib.request.urlopen(request, timeout=900) as response:
                    data = json.load(response)
                choice = data["choices"][0]
                result.update(
                    output=choice["message"].get("content") or "",
                    status="completed",
                    finish_reason=choice.get("finish_reason"),
                    usage=data.get("usage"),
                    logprobs=choice.get("logprobs"),
                    input_audit=data.get("input_audit"),
                    batch_audit=data.get("batch_audit"),
                    attempts=1,
                )
                if config.get("boolean_token_scores"):
                    result.update(boolean_token_score(choice, row["task_id"], protocol))
            except urllib.error.HTTPError as error:
                result.update(
                    output="",
                    status="transport_error",
                    error=str(error),
                    detail=error.read().decode()[:1000],
                    attempts=1,
                )
            except (OSError, ValueError, KeyError) as error:
                result.update(output="", status="transport_error", error=str(error), attempts=1)
            result["request_latency_seconds"] = time.monotonic() - request_started
            return result

        if config.get("format_preflight_per_task") and not done:
            selected = []
            for task in sorted({r["task_id"] for r in rows}):
                candidates = sorted(
                    (r for r in rows if r["task_id"] == task),
                    key=lambda r: len(json.dumps(r["messages"], ensure_ascii=False)),
                )
                selected.extend(candidates[: config["format_preflight_per_task"]])
            checks = []
            for row in selected:
                result = infer(row)
                valid = False
                try:
                    parsed = json.loads(result["output"])
                    field = protocol["prediction_targets"][row["task_id"]]["field"]
                    valid = (
                        result.get("finish_reason") == "stop"
                        and isinstance(parsed, dict)
                        and set(parsed) == {field}
                        and type(parsed[field]) is bool
                    )
                except (ValueError, KeyError, TypeError):
                    pass
                checks.append({"result": result, "valid_format": valid})
            passed = bool(checks) and all(c["valid_format"] for c in checks)
            write(
                out / "FORMAT_PREFLIGHT.json",
                {
                    "passed": passed,
                    "checks": checks,
                    "labels_read": False,
                    "selection": "Shortest complete requests, fixed count per task; no reference access",
                    "protocol": config.get("output_protocol"),
                },
            )
            if not passed:
                raise RuntimeError("Output format preflight failed; full inference not started")

        inference_started = time.monotonic()
        session_completed = 0
        latency_sum = 0.0
        statuses = Counter(r["status"] for r in previous)
        prompt_tokens = completion_tokens = 0

        def progress(status):
            elapsed = time.monotonic() - inference_started
            return {
                "status": status,
                "completed": len(done),
                "total": len(rows),
                "status_counts": dict(statuses),
                "session": {
                    "completed": session_completed,
                    "elapsed_seconds": elapsed,
                    "rows_per_second": session_completed / elapsed if elapsed else 0,
                    "mean_request_latency_seconds": latency_sum / session_completed if session_completed else None,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "completion_tokens_per_second": completion_tokens / elapsed if elapsed else 0,
                    "workers": workers,
                    "max_inflight": max_inflight,
                    "timing_scope": "current invocation inference only; excludes loading and preflight",
                },
            }

        write(out / "STATUS.json", progress("RUNNING"))
        with (
            path.open("a", buffering=1) as handle,
            concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            pending = iter(r for r in rows if (r["center"], r["sample_id"]) not in done)
            futures = set()

            def replenish():
                while len(futures) < max_inflight:
                    row = next(pending, None)
                    if row is None:
                        break
                    futures.add(pool.submit(infer, row))

            replenish()
            while futures:
                finished, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in finished:
                    futures.remove(future)
                    result = future.result()
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                    done.add((result["center"], result["sample_id"]))
                    session_completed += 1
                    latency_sum += result["request_latency_seconds"]
                    statuses[result["status"]] += 1
                    usage = result.get("usage") or {}
                    prompt_tokens += usage.get("prompt_tokens") or 0
                    completion_tokens += usage.get("completion_tokens") or 0
                    if len(done) % 20 == 0 or len(done) == len(rows):
                        write(out / "STATUS.json", progress("RUNNING"))
                replenish()
        write(
            out / "COMPLETE.json",
            {
                "status": "ALL_INPUTS_ATTEMPTED",
                "rows": len(done),
                "labels_read": False,
                "temperature": 0,
                "max_tokens": config.get("max_tokens", 1024),
                "truncation": False,
                "output_protocol": config.get("output_protocol", "original"),
                "runtime": progress("ALL_INPUTS_ATTEMPTED"),
            },
        )
        write(out / "STATUS.json", progress("ALL_INPUTS_ATTEMPTED"))
    finally:
        if server is not None and server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        run(args.config)
    except Exception as error:
        directory = Path(json.loads(args.config.read_text())["output"])
        directory.mkdir(parents=True, exist_ok=True)
        write(directory / "STATUS.json", {"status": "FAILED", "error": str(error)})
        raise


if __name__ == "__main__":
    main()
