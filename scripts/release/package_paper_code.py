"""Export the selected paper code and reproducibility documentation."""

import argparse
import ast
import csv
import json
import shutil
import zipfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKIP = {".git", ".venv", "__pycache__", ".ruff_cache", ".archive"}


def collect_files(config):
    files = set()
    for name in config["include"]:
        source = ROOT / name
        if not source.resolve().is_relative_to(ROOT):
            raise ValueError(f"Package input is outside this repository: {name}")
        if not source.exists():
            raise FileNotFoundError(f"Missing package input: {name}")
        candidates = source.rglob("*") if source.is_dir() else [source]
        for path in candidates:
            if any(part in SKIP for part in path.relative_to(ROOT).parts):
                continue
            if path.is_symlink():
                raise ValueError(f"Package inputs must be regular files: {path}")
            if path.is_file():
                files.add(path.relative_to(ROOT))
    return sorted(files)


def export(output, config):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new export directory")
    files = collect_files(config)
    for name in config["include"]:
        source = (ROOT / name).resolve()
        if source.is_dir() and output.is_relative_to(source):
            raise ValueError("Export output must be outside the selected source directories")
    name = config["package_name"]
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError("package_name must be a directory name")
    package = output / name
    package.mkdir(parents=True)
    manifest = []
    python_files = 0
    for relative in files:
        source, target = ROOT / relative, package / relative
        before = source.stat()
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ino,
        ) or source.read_bytes() != target.read_bytes():
            raise ValueError(f"Source changed while exporting: {relative}")
        if target.suffix == ".py":
            ast.parse(target.read_text(encoding="utf-8"), filename=str(relative))
            python_files += 1
        manifest.append({"path": relative.as_posix(), "bytes": target.stat().st_size})
    with (package / "FILE_MANIFEST.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "bytes"])
        writer.writeheader()
        writer.writerows(manifest)
    audit = {
        "scope": "source_export_only",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "payload_files": len(manifest),
        "parsed_python_files": python_files,
        "source_bytes_match": True,
        "content_digests_computed": False,
    }
    (package / "BUNDLE_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    archive = output / f"{name}.zip"
    members = sorted(path for path in package.rglob("*") if path.is_file())
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in members:
            bundle.write(path, path.relative_to(output).as_posix())
    with zipfile.ZipFile(archive) as bundle:
        expected = {path.relative_to(output).as_posix(): path for path in members}
        if len(bundle.namelist()) != len(expected) or set(bundle.namelist()) != expected.keys():
            raise ValueError("Archive members differ from the exported files")
        for member, path in expected.items():
            if bundle.read(member) != path.read_bytes():
                raise ValueError(f"Archive content differs: {member}")
    audit["archive_members"] = len(members)
    audit["archive_bytes"] = archive.stat().st_size
    audit["archive_bytes_match"] = True
    (output / "BUNDLE_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return archive, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "cfg/release/paper_code_bundle.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    archive, audit = export(args.output, config)
    print(json.dumps({"archive": str(archive), **audit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
