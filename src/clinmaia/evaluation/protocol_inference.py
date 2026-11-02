"""Run protocol inference against a local OpenAI-compatible service, without labels."""

import argparse
import asyncio
import json
import os
import time
from collections import Counter
from pathlib import Path

import aiohttp

from clinmaia.clinical.general_obstetrics import LEGACY_PROFILE, PROFILE, write_json
from clinmaia.data.general_obstetrics import iter_s3_protocol_inputs
from clinmaia.evaluation.provenance import protocol_inference_source_paths


def transported(row, root):
    """Convert reviewed image blocks to service URLs, retaining input-only roles."""
    messages = []
    if [m["role"] for m in row["messages"]] != ["system", "user"]:
        raise ValueError("Only input messages may reach inference")
    for message in row["messages"]:
        content = message["content"]
        if isinstance(content, list):
            blocks = []
            for block in content:
                if block["type"] == "image":
                    path = Path(block["image"]).resolve(strict=True)
                    if not path.is_relative_to(root):
                        raise ValueError("Image outside reviewed input root")
                    blocks.append({"type": "image_url", "image_url": {"url": path.as_uri()}})
                else:
                    blocks.append(block)
            content = blocks
        messages.append({"role": message["role"], "content": content})
    return messages


def audit_inputs(root, split, *, profile=PROFILE):
    """Inspect actual input artifacts without reading labels or contacting a model."""
    root = Path(root).resolve(strict=True)
    tasks, modalities = Counter(), Counter()
    count = 0
    for row in iter_s3_protocol_inputs(root, split, profile=profile):
        if row["metadata"]["task_type"] != "prediction":
            raise ValueError("This inference run is scoped to three prediction tasks")
        messages = transported(row, root)
        tasks[row["metadata"]["task_id"]] += 1
        for message in messages:
            if isinstance(message["content"], list):
                modalities.update(block["type"] for block in message["content"])
        count += 1
    manifest = json.loads((root / "MANIFEST.json").read_text())
    actual = {f"{split}/prediction/{task}": value for task, value in tasks.items()}
    expected = {key: value for key, value in manifest["counts"].items() if key.startswith(split + "/")}
    if not count or actual != expected:
        raise ValueError("Actual input counts differ from the dataset manifest")
    return {
        "status": "PASS_PROTOCOL_INPUT_STRUCTURE",
        "split": split,
        "rows": count,
        "tasks": dict(tasks),
        "modality_blocks": dict(modalities),
        "protocol_version": manifest["protocol_version"],
        "only_system_user_present": True,
        "model_requests": 0,
        "labels_read": False,
        "checks": [
            "protocol prompts",
            "unique sample identity",
            "partition",
            "manifest counts",
            "contained media",
            "message roles",
        ],
        "limits": "Input structure only; source chronology, clinical labels and patient partition audit remain separate.",
    }


async def request_prediction(session, row, root, args):
    """Request one answer, retrying only transient transport failures."""
    body = {
        "model": args.model,
        "messages": transported(row, root),
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if args.collect_logprobs:
        body.update(logprobs=True, top_logprobs=20)
    result = {
        "sample_id": row["metadata"]["sample_id"],
        "task_id": row["metadata"]["task_id"],
        "output": "",
        "status": "transport_error",
    }
    for attempt in range(3):
        result["transport_attempts"] = attempt + 1
        retry = False
        try:
            async with session.post(args.endpoint, json=body) as response:
                if response.status != 200:
                    result["error"] = f"HTTP {response.status}"
                    retry = response.status in {408, 429} or response.status >= 500
                else:
                    data = await response.json()
                    choice = data["choices"][0]
                    result.update(
                        output=choice["message"].get("content") or "",
                        status="completed",
                        finish_reason=choice.get("finish_reason"),
                        usage=data.get("usage"),
                    )
                    if args.collect_logprobs:
                        result["logprobs"] = choice.get("logprobs")
                    result.pop("error", None)
                    return result
        except (TimeoutError, aiohttp.ClientConnectionError, aiohttp.ClientPayloadError) as error:
            result["error"] = str(error)
            retry = True
        except (aiohttp.ClientError, ValueError, KeyError, IndexError, TypeError) as error:
            result["error"] = f"Invalid service response: {error}"
        if not retry or attempt == 2:
            break
        await asyncio.sleep(2**attempt)
    return result


async def run(args):
    """Write per-case outputs and transport status for an explicit reviewed input split."""
    if args.concurrency < 1 or args.max_tokens < 1:
        raise ValueError("concurrency and max_tokens must be positive")
    os.umask(0o077)
    root = args.root.resolve(strict=True)
    rows = list(iter_s3_protocol_inputs(root, args.split, profile=args.protocol_profile))
    if any(r["metadata"]["task_type"] != "prediction" for r in rows):
        raise ValueError("This inference run is scoped to three prediction tasks")
    for row in rows:
        transported(row, root)
    args.output.mkdir(parents=True, exist_ok=False)
    semaphore = asyncio.Semaphore(args.concurrency)
    done, statuses = 0, Counter()
    started = time.monotonic()
    manifest = {
        "dataset_root": str(root),
        "split": args.split,
        "protocol_profile": args.protocol_profile,
        "rows": len(rows),
        "model": args.model,
        "endpoint": args.endpoint,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "only_system_user_sent": True,
        "labels_read_by_inference": False,
        "prompt_truncation": False,
        "enable_thinking": False,
        "collect_logprobs": args.collect_logprobs,
        "pid": os.getpid(),
        "source_files": [str(path) for path in protocol_inference_source_paths(Path(__file__).resolve().parents[3])],
    }
    write_json(args.output / "INFERENCE_CONFIG.json", manifest)
    with (args.output / "predictions.jsonl").open("x") as output:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as session:

            async def one(row):
                nonlocal done
                async with semaphore:
                    result = await request_prediction(session, row, root, args)
                    output.write(json.dumps(result, ensure_ascii=False) + "\n")
                    output.flush()
                    statuses[result["status"]] += 1
                    done += 1
                    if done % 100 == 0 or done == len(rows):
                        progress = {
                            "completed": done,
                            "total": len(rows),
                            "elapsed_seconds": time.monotonic() - started,
                            "statuses": dict(statuses),
                        }
                        write_json(args.output / "PROGRESS.json", progress)
                        print(json.dumps(progress), flush=True)

            await asyncio.gather(*(one(row) for row in rows))
    write_json(
        args.output / "INFERENCE_COMPLETE.json",
        {
            **manifest,
            "statuses": dict(statuses),
            "elapsed_seconds": time.monotonic() - started,
            "all_inputs_attempted": done == len(rows),
        },
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protocol-profile", choices=[PROFILE, LEGACY_PROFILE], default=PROFILE)
    parser.add_argument("--split", choices=["val", "test", "hva100"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", help="Required for inference, unused for --validate-only.")
    parser.add_argument("--model", help="Required for inference, unused for --validate-only.")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--collect-logprobs", action="store_true")
    parser.add_argument(
        "--validate-only", action="store_true", help="Audit actual input structure and media; make no model requests."
    )
    args = parser.parse_args(argv)
    if args.concurrency < 1 or args.max_tokens < 1:
        parser.error("--concurrency and --max-tokens must be positive")
    if args.validate_only:
        if args.output.exists():
            raise FileExistsError("Use a new audit output directory")
        report = audit_inputs(args.root, args.split, profile=args.protocol_profile)
        args.output.mkdir(parents=True, mode=0o700)
        write_json(args.output / "INPUT_AUDIT.json", report)
        print(json.dumps(report, ensure_ascii=False))
        return
    if not args.endpoint or not args.model:
        parser.error("--endpoint and --model are required for inference")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
