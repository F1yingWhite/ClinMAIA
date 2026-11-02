from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import mimetypes
import tarfile
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

IMAGE_EXTENSIONS = {
    ".bmp",
    ".gif",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}
TAR_BLOCK_SIZE = 512


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pack ClinMAIA JSONL SFT rows and referenced image files into WebDataset-compatible tar shards. "
            "The builder uses only the Python standard library; training can read the output with webdataset."
        )
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "test"], help="JSONL split names under input-dir.")
    parser.add_argument("--shard-size-mb", type=int, default=2048, help="Approximate maximum uncompressed tar size.")
    parser.add_argument(
        "--max-samples-per-shard", type=int, default=0, help="Optional hard sample count cap per shard."
    )
    parser.add_argument(
        "--skip-missing-media",
        action="store_true",
        help="Skip rows with missing referenced media instead of failing the build.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read and validate rows, but do not write tar shards.",
    )
    return parser.parse_args(argv)


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def tar_size_for(payload_size: int) -> int:
    return TAR_BLOCK_SIZE + int(math.ceil(payload_size / TAR_BLOCK_SIZE)) * TAR_BLOCK_SIZE


def normalize_sample_key(row: dict[str, Any], split: str, index: int) -> str:
    raw = str(row.get("sample_id") or row.get("id") or f"{split}-{index:09d}")
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    safe = "".join(ch if ch.isalnum() else "-" for ch in raw.lower()).strip("-")
    safe = "-".join(part for part in safe.split("-") if part)
    if not safe:
        safe = f"{split}-{index:09d}"
    return f"{safe[:120]}-{digest}"


def iter_message_image_paths(value: Any) -> Iterable[Path]:
    if isinstance(value, dict):
        image = value.get("image")
        if isinstance(image, str) and image.strip():
            yield Path(image)
        for nested in value.values():
            yield from iter_message_image_paths(nested)
    elif isinstance(value, list):
        for item in value:
            yield from iter_message_image_paths(item)


def collect_media_paths(row: dict[str, Any]) -> list[Path]:
    paths: list[Path] = []
    image_path = row.get("image_path")
    if isinstance(image_path, str) and image_path.strip():
        paths.append(Path(image_path))
    for path in iter_message_image_paths(row.get("messages")):
        paths.append(path)

    seen = set()
    unique_paths = []
    for path in paths:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique_paths.append(path)
    return unique_paths


def media_extension(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return suffix.lstrip(".")
    guessed, _ = mimetypes.guess_type(path.name)
    if guessed and guessed.startswith("image/"):
        return guessed.removeprefix("image/").replace("jpeg", "jpg")
    return "bin"


def add_bytes_to_tar(tar: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    info.mtime = 0
    tar.addfile(info, io.BytesIO(payload))


class ShardWriter:
    def __init__(self, output_dir: Path, split: str, max_shard_bytes: int, max_samples_per_shard: int, dry_run: bool):
        self.output_dir = output_dir
        self.split = split
        self.max_shard_bytes = max_shard_bytes
        self.max_samples_per_shard = max_samples_per_shard
        self.dry_run = dry_run
        self.shard_index = -1
        self.current_size = 0
        self.current_samples = 0
        self.current_path: Path | None = None
        self.tar: tarfile.TarFile | None = None
        self.shards: list[dict[str, Any]] = []

    def close(self) -> None:
        if self.tar is not None:
            self.tar.close()
            self.tar = None
        if self.current_path is not None and self.current_samples:
            self.shards[-1]["samples"] = self.current_samples
            self.shards[-1]["approx_uncompressed_bytes"] = self.current_size
            if not self.dry_run and self.current_path.exists():
                self.shards[-1]["tar_bytes"] = self.current_path.stat().st_size
        self.current_path = None
        self.current_size = 0
        self.current_samples = 0

    def _open_next(self) -> None:
        self.close()
        self.shard_index += 1
        filename = f"{self.split}-{self.shard_index:06d}.tar"
        self.current_path = self.output_dir / filename
        self.shards.append(
            {
                "name": filename,
                "split": self.split,
                "samples": 0,
                "approx_uncompressed_bytes": 0,
            }
        )
        if not self.dry_run:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.tar = tarfile.open(self.current_path, "w")  # noqa: SIM115 - closed when the shard rotates.

    def _needs_next_shard(self, sample_tar_size: int) -> bool:
        if self.current_path is None:
            return True
        if self.current_samples == 0:
            return False
        if self.max_samples_per_shard and self.current_samples >= self.max_samples_per_shard:
            return True
        return self.current_size + sample_tar_size > self.max_shard_bytes

    def write_sample(self, key: str, json_payload: bytes, media_payloads: list[tuple[str, bytes]]) -> None:
        sample_tar_size = tar_size_for(len(json_payload))
        for _, payload in media_payloads:
            sample_tar_size += tar_size_for(len(payload))
        if self._needs_next_shard(sample_tar_size):
            self._open_next()

        if self.tar is not None:
            add_bytes_to_tar(self.tar, f"{key}.json", json_payload)
            for extension, payload in media_payloads:
                add_bytes_to_tar(self.tar, f"{key}.{extension}", payload)

        self.current_size += sample_tar_size
        self.current_samples += 1


def prepare_sample(
    row: dict[str, Any],
    split: str,
    index: int,
    *,
    skip_missing_media: bool,
) -> tuple[str, bytes, list[tuple[str, bytes]], list[str]] | None:
    key = normalize_sample_key(row, split, index)
    media_paths = collect_media_paths(row)
    missing = [str(path) for path in media_paths if not path.exists()]
    if missing:
        if skip_missing_media:
            return None
        raise FileNotFoundError(f"Missing media for split={split} sample={key}: {missing[:3]}")

    media_payloads: list[tuple[str, bytes]] = []
    media_members: list[dict[str, str]] = []
    extension_counts: Counter[str] = Counter()
    for path in media_paths:
        extension = media_extension(path)
        extension_counts[extension] += 1
        member_extension = (
            extension if extension_counts[extension] == 1 else f"{extension}{extension_counts[extension]}"
        )
        media_payloads.append((member_extension, path.read_bytes()))
        media_members.append(
            {
                "member": f"{key}.{member_extension}",
                "original_path": str(path),
                "type": "image" if extension in {ext.lstrip(".") for ext in IMAGE_EXTENSIONS} else "binary",
            }
        )

    packed = dict(row)
    if media_members:
        packed["_webdataset"] = {
            "key": key,
            "split": split,
            "media": media_members,
            "note": "Use the tar sample media payloads during training; original paths are provenance only.",
        }
    else:
        packed["_webdataset"] = {"key": key, "split": split, "media": []}
    json_payload = (json_dumps(packed) + "\n").encode("utf-8")
    return key, json_payload, media_payloads, [item["type"] for item in media_members]


def build_split(args: argparse.Namespace, split: str) -> dict[str, Any]:
    input_path = args.input_dir / f"{split}.jsonl"
    if not input_path.exists():
        raise FileNotFoundError(f"Missing split JSONL: {input_path}")

    max_shard_bytes = args.shard_size_mb * 1024 * 1024
    writer = ShardWriter(args.output_dir, split, max_shard_bytes, args.max_samples_per_shard, args.dry_run)
    stats: Counter[str] = Counter()
    modality_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    media_type_counts: Counter[str] = Counter()

    try:
        for index, row in enumerate(read_jsonl(input_path)):
            prepared = prepare_sample(row, split, index, skip_missing_media=args.skip_missing_media)
            if prepared is None:
                stats["skipped_missing_media"] += 1
                continue
            key, json_payload, media_payloads, media_types = prepared
            writer.write_sample(key, json_payload, media_payloads)
            stats["samples"] += 1
            if media_payloads:
                stats["samples_with_media"] += 1
                stats["media_files"] += len(media_payloads)
            modality_counts[str(row.get("modality") or "unknown")] += 1
            task_counts[str(row.get("task_key") or "unknown")] += 1
            media_type_counts.update(media_types)
    finally:
        writer.close()

    return {
        "split": split,
        "input_path": str(input_path),
        "samples": stats["samples"],
        "samples_with_media": stats["samples_with_media"],
        "skipped_missing_media": stats["skipped_missing_media"],
        "media_files": stats["media_files"],
        "media_types": dict(sorted(media_type_counts.items())),
        "modalities": dict(sorted(modality_counts.items())),
        "tasks": dict(sorted(task_counts.items())),
        "shards": writer.shards,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.shard_size_mb <= 0:
        raise ValueError("--shard-size-mb must be positive")
    if args.max_samples_per_shard < 0:
        raise ValueError("--max-samples-per-shard must be >= 0")
    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    split_stats = {split: build_split(args, split) for split in args.splits}
    manifest = {
        "format": "webdataset-tar",
        "build_time_utc": datetime.now(UTC).isoformat(),
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "dry_run": args.dry_run,
        "shard_size_mb": args.shard_size_mb,
        "max_samples_per_shard": args.max_samples_per_shard,
        "skip_missing_media": args.skip_missing_media,
        "splits": split_stats,
        "reader_hint": {
            "python": "import webdataset as wds; ds = wds.WebDataset('train-{000000..000999}.tar').decode('pil').to_tuple('json', 'png')",
            "note": "Text-only samples contain only .json. Image samples contain .json plus image payloads sharing the same key.",
        },
    }
    if not args.dry_run:
        (args.output_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
