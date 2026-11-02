"""List ZIP, TAR and RAR members, including split volumes and nested ZIPs.

Matching paths, sizes and stored CRC values identify copies; conflicting entries
remain separate. Outputs are inventory.sqlite, three CSV tables and summary.json.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tarfile
import tempfile
import zipfile
from collections.abc import Buffer, Iterable, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO

ARCHIVE_SUFFIXES = (
    ".zip",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".rar",
    ".7z",
)

SPLIT_PATTERNS = (
    re.compile(r"^(?P<base>.+)\.(?P<ext>zip|tar|tar\.gz|tgz|rar|7z)\.(?P<number>\d{3,})$", re.IGNORECASE),
    re.compile(r"^(?P<base>.+)\.(?P<ext>z|r)(?P<number>\d{2,})$", re.IGNORECASE),
    re.compile(r"^(?P<base>.+)\.(?P<ext>7z)\.(?P<number>\d{2,})$", re.IGNORECASE),
    re.compile(r"^(?P<base>.+)\.part(?P<number>\d+)\.rar$", re.IGNORECASE),
)

SCHEMA = """
CREATE TABLE archive_parts (
    part_id INTEGER PRIMARY KEY,
    archive_group TEXT NOT NULL,
    archive_path TEXT NOT NULL,
    archive_name TEXT NOT NULL,
    part_number INTEGER NOT NULL,
    part_count INTEGER NOT NULL,
    archive_format TEXT NOT NULL,
    status TEXT NOT NULL,
    member_count INTEGER NOT NULL DEFAULT 0,
    error TEXT
);

CREATE TABLE logical_members (
    member_id INTEGER PRIMARY KEY,
    namespace TEXT NOT NULL,
    member_path TEXT NOT NULL,
    member_type TEXT NOT NULL,
    extension TEXT NOT NULL DEFAULT '',
    size_bytes INTEGER,
    crc32 TEXT,
    modified_at TEXT,
    encrypted INTEGER NOT NULL DEFAULT 0,
    nested_depth INTEGER NOT NULL DEFAULT 0,
    copy_count INTEGER NOT NULL DEFAULT 1,
    UNIQUE (namespace, member_path, member_type, size_bytes, crc32)
);

CREATE TABLE member_copies (
    copy_id INTEGER PRIMARY KEY,
    member_id INTEGER NOT NULL REFERENCES logical_members(member_id),
    part_id INTEGER NOT NULL REFERENCES archive_parts(part_id),
    archive_path TEXT NOT NULL,
    member_path TEXT NOT NULL,
    nested_depth INTEGER NOT NULL DEFAULT 0,
    error TEXT
);

CREATE INDEX member_copies_member ON member_copies(member_id);
CREATE INDEX logical_members_path ON logical_members(namespace, member_path);
"""


@dataclass(frozen=True)
class ArchivePart:
    """One physical file that belongs to a logical archive."""

    path: Path
    group: str
    number: int
    total: int
    archive_format: str

    @property
    def is_primary(self) -> bool:
        """Return whether this part starts a format that can be read directly."""
        name = self.path.name.lower()
        if name.endswith((".z01", ".r00", ".r01", ".7z.001")):
            return True
        if re.search(r"\.(zip|tar|tar\.gz|tgz|rar|7z)\.0*1$", name):
            return True
        if re.search(r"\.part0*1\.rar$", name):
            return True
        return self.number == 1


@dataclass(frozen=True)
class Member:
    path: str
    member_type: str
    size_bytes: int | None
    crc32: str | None
    modified_at: str | None
    encrypted: bool
    nested_depth: int = 0
    error: str | None = None


class ArchiveError(RuntimeError):
    """Raised when the requested inventory cannot be built."""


def _created_at() -> str:
    return datetime.now(UTC).isoformat()


def _true_size(path: Path) -> int:
    if path.is_symlink():
        raise ArchiveError(f"Archive inputs must not be symbolic links: {path}")
    if not path.is_file():
        raise ArchiveError(f"Archive input is not a regular file: {path}")
    return path.stat().st_size


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _split_spec(name: str) -> tuple[str, str, int] | None:
    for pattern in SPLIT_PATTERNS:
        match = pattern.match(name)
        if not match:
            continue
        base = match.group("base")
        extension = match.group("ext").lower()
        number = int(match.group("number"))
        if extension in {"z", "r", "7z"}:
            group = f"{base}.{'zip' if extension == 'z' else extension}"
        else:
            group = f"{base}.{extension}"
        return group, extension, number
    return None


def _archive_format(name: str) -> str:
    lowered = name.lower()
    for suffix in (".tar.gz", ".tgz", ".zip", ".tar", ".rar", ".7z"):
        if lowered.endswith(suffix):
            return suffix.lstrip(".")
    return "unknown"


def group_archives(paths: Iterable[Path]) -> list[ArchivePart]:
    """Group split volume files into one logical archive per delivery."""
    found: dict[str, list[tuple[Path, int]]] = {}
    plain: dict[str, Path] = {}
    unique: dict[Path, Path] = {}
    for path in paths:
        unique.setdefault(path.resolve(), path)
    for path in unique.values():
        _true_size(path)
        split = _split_spec(path.name)
        if split is None:
            plain[path.name] = path
            continue
        group, _extension, number = split
        found.setdefault(group, []).append((path, number))
    parts: list[ArchivePart] = []
    for group, entries in sorted(found.items()):
        main = plain.pop(group, None)
        entries.sort(key=lambda item: (item[1], item[0].name))
        archive_format = _archive_format(group)
        if main is not None:
            main_number = -1 if archive_format == "rar" else max(number for _, number in entries) + 1
            entries.append((main, main_number))
            entries.sort(key=lambda item: (item[1], item[0].name))
        total = len(entries)
        for path, number in entries:
            parts.append(ArchivePart(path, group, number, total, archive_format))
    for name, path in plain.items():
        parts.append(ArchivePart(path, name, 1, 1, _archive_format(path.name)))
    return sorted(parts, key=lambda part: (part.group, part.number, part.path.name))


class ConcatenatedReader(io.RawIOBase):
    """Seekable view over split archive parts without copying their bytes."""

    def __init__(self, paths: Sequence[Path]):
        super().__init__()
        self._paths = list(paths)
        self._sizes = [_true_size(path) for path in paths]
        self._starts: list[int] = []
        offset = 0
        for size in self._sizes:
            self._starts.append(offset)
            offset += size
        self._length = offset
        self._position = 0
        self._handle: io.BufferedReader | None = None
        self._handle_index: int | None = None

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            position = offset
        elif whence == os.SEEK_CUR:
            position = self._position + offset
        elif whence == os.SEEK_END:
            position = self._length + offset
        else:
            raise ValueError("Unsupported seek mode")
        self._position = max(0, min(position, self._length))
        return self._position

    def _open(self, index: int) -> io.BufferedReader:
        if self._handle is None or self._handle_index != index:
            if self._handle is not None:
                self._handle.close()
            self._handle = self._paths[index].open("rb")
            self._handle_index = index
        return self._handle

    def readinto(self, buffer: Buffer) -> int:
        if self._position >= self._length:
            return 0
        index = bisect.bisect_right(self._starts, self._position) - 1
        handle = self._open(index)
        local = self._position - self._starts[index]
        handle.seek(local)
        view = memoryview(buffer).cast("B")
        chunk = handle.read(min(len(view), self._sizes[index] - local))
        view[: len(chunk)] = chunk
        self._position += len(chunk)
        return len(chunk)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        super().close()


def _iso_from_zip(info: zipfile.ZipInfo) -> str | None:
    try:
        return datetime(*info.date_time).isoformat()
    except (TypeError, ValueError):
        return None


def _normalise_member(name: str) -> str:
    value = name.replace("\\", "/").lstrip("/")
    while value.startswith("./"):
        value = value[2:]
    if not value or value == ".":
        return ""
    return value


def _iter_zip(stream: io.BufferedIOBase | io.RawIOBase, depth: int) -> Iterator[Member]:
    with zipfile.ZipFile(stream) as archive:
        for info in archive.infolist():
            path = _normalise_member(info.filename)
            if not path:
                continue
            member_type = "directory" if info.is_dir() else "file"
            yield Member(
                path=path,
                member_type=member_type,
                size_bytes=None if info.is_dir() else info.file_size,
                crc32=None if info.is_dir() else f"{info.CRC:08x}",
                modified_at=_iso_from_zip(info),
                encrypted=bool(info.flag_bits & 0x1),
                nested_depth=depth,
            )


def _iter_tar(stream: io.BufferedIOBase | io.RawIOBase, depth: int) -> Iterator[Member]:
    with tarfile.open(fileobj=stream, mode="r:*") as archive:
        for info in archive:
            path = _normalise_member(info.name)
            if not path:
                continue
            member_type = "directory" if info.isdir() else "file"
            yield Member(
                path=path,
                member_type=member_type,
                size_bytes=None if info.isdir() else info.size,
                crc32=None,
                modified_at=datetime.fromtimestamp(info.mtime, UTC).isoformat() if info.mtime else None,
                encrypted=False,
                nested_depth=depth,
            )


_RAR_LINE = re.compile(
    r"^\s*[\-d].{9}\s+(?P<size>\d+)\s+(?P<date>\d{4}-\d{2}-\d{2})\s+(?P<time>\d{2}:\d{2})\s+(?P<name>.*?)\s*$"
)


def _iter_rar(path: Path, depth: int) -> Iterator[Member]:
    executable = shutil.which("unrar")
    if executable is None:
        raise ArchiveError("RAR listing requires the 'unrar' executable")
    completed = subprocess.run(
        [executable, "lt", "-p-", "-y", str(path.resolve())],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    output = completed.stdout
    if completed.returncode not in {0, 10}:
        raise ArchiveError(f"unrar could not list {path.name}: {completed.stderr.strip() or completed.stdout.strip()}")
    matched = False
    for line in output.splitlines():
        match = _RAR_LINE.match(line)
        if not match:
            continue
        matched = True
        name = _normalise_member(match.group("name"))
        if not name:
            continue
        yield Member(
            path=name,
            member_type="file",
            size_bytes=int(match.group("size")),
            crc32=None,
            modified_at=f"{match.group('date')}T{match.group('time')}:00",
            encrypted=False,
            nested_depth=depth,
        )
    if not matched and output.strip():
        raise ArchiveError(f"Could not parse the unrar listing for {path.name}")


def _iter_archive(path: Path, depth: int) -> Iterator[Member]:
    archive_format = _archive_format(path.name)
    if archive_format in {"zip", "tar", "tar.gz", "tgz"}:
        with path.open("rb") as stream:
            if archive_format == "zip":
                yield from _iter_zip(stream, depth)
            else:
                yield from _iter_tar(stream, depth)
    elif archive_format == "rar":
        yield from _iter_rar(path, depth)
    elif archive_format == "7z":
        raise ArchiveError("7z listing is not supported; convert the archive to zip or install the '7z' tool")
    else:
        raise ArchiveError(f"Unsupported archive format: {path.name}")


def _open_nested(stream: IO[bytes], limit: int) -> io.BytesIO | None:
    """Read a nested zip into memory up to a fixed limit."""
    buffer = io.BytesIO()
    while True:
        chunk = stream.read(1024 * 1024)
        if not chunk:
            break
        if buffer.tell() + len(chunk) > limit:
            return None
        buffer.write(chunk)
    buffer.seek(0)
    return buffer


def _iter_nested_zip(
    outer: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    parent: str,
    depth: int,
    max_nested_bytes: int,
    max_depth: int,
) -> Iterator[Member]:
    if depth >= max_depth:
        return
    if info.file_size > max_nested_bytes:
        return
    with outer.open(info) as raw:
        payload = _open_nested(raw, max_nested_bytes)
    if payload is None:
        return
    try:
        for nested in _iter_zip(payload, depth + 1):
            yield Member(
                path=f"{parent}/{nested.path}",
                member_type=nested.member_type,
                size_bytes=nested.size_bytes,
                crc32=nested.crc32,
                modified_at=nested.modified_at,
                encrypted=nested.encrypted,
                nested_depth=depth + 1,
            )
    except (zipfile.BadZipFile, OSError):
        return


def _iter_with_nested(path: Path, max_nested_bytes: int, max_depth: int) -> Iterator[Member]:
    archive_format = _archive_format(path.name)
    if archive_format != "zip":
        yield from _iter_archive(path, 0)
        return
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            member_path = _normalise_member(info.filename)
            if not member_path:
                continue
            member_type = "directory" if info.is_dir() else "file"
            yield Member(
                path=member_path,
                member_type=member_type,
                size_bytes=None if info.is_dir() else info.file_size,
                crc32=None if info.is_dir() else f"{info.CRC:08x}",
                modified_at=_iso_from_zip(info),
                encrypted=bool(info.flag_bits & 0x1),
                nested_depth=0,
            )
            if member_type == "file" and member_path.lower().endswith(".zip"):
                yield from _iter_nested_zip(
                    archive,
                    info,
                    member_path,
                    0,
                    max_nested_bytes,
                    max_depth,
                )


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    return connection


def _insert_member(
    connection: sqlite3.Connection,
    part_id: int,
    archive_path: str,
    member: Member,
    namespace: str,
) -> None:
    row = connection.execute(
        "SELECT member_id FROM logical_members "
        "WHERE namespace=? AND member_path=? AND member_type=? AND size_bytes IS ? AND crc32 IS ?",
        (
            namespace,
            member.path,
            member.member_type,
            member.size_bytes,
            member.crc32,
        ),
    ).fetchone()
    if row is None:
        extension = ""
        if member.member_type == "file":
            name = member.path.rsplit("/", 1)[-1]
            extension = name.rsplit(".", 1)[-1].lower() if "." in name else ""
        cursor = connection.execute(
            "INSERT INTO logical_members "
            "(namespace, member_path, member_type, extension, size_bytes, crc32, modified_at, encrypted, nested_depth) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                namespace,
                member.path,
                member.member_type,
                extension,
                member.size_bytes,
                member.crc32,
                member.modified_at,
                int(member.encrypted),
                member.nested_depth,
            ),
        )
        assert cursor.lastrowid is not None
        member_id = cursor.lastrowid
    else:
        member_id = int(row["member_id"])
        connection.execute(
            "UPDATE logical_members SET copy_count=copy_count+1 WHERE member_id=?",
            (member_id,),
        )
    connection.execute(
        "INSERT INTO member_copies (member_id, part_id, archive_path, member_path, nested_depth, error) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (member_id, part_id, archive_path, member.path, member.nested_depth, member.error),
    )


def _record_part(
    connection: sqlite3.Connection,
    part: ArchivePart,
    members: Iterable[Member],
    namespace: str,
    archive_label: str,
) -> None:
    cursor = connection.execute(
        "INSERT INTO archive_parts "
        "(archive_group, archive_path, archive_name, part_number, part_count, archive_format, status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            part.group,
            _display_path(part.path),
            part.path.name,
            part.number,
            part.total,
            part.archive_format,
            "listed",
        ),
    )
    assert cursor.lastrowid is not None
    part_id = cursor.lastrowid
    count = 0
    for member in members:
        _insert_member(connection, part_id, archive_label, member, namespace)
        count += 1
    connection.execute("UPDATE archive_parts SET member_count=? WHERE part_id=?", (count, part_id))


def _write_csv(path: Path, connection: sqlite3.Connection, query: str) -> None:
    cursor = connection.execute(query)
    headers = [description[0] for description in cursor.description]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(cursor)


def _summary(connection: sqlite3.Connection, inputs: Sequence[Path], output: Path) -> dict:
    parts = connection.execute("SELECT count(*) FROM archive_parts").fetchone()[0]
    groups = connection.execute("SELECT count(DISTINCT archive_group) FROM archive_parts").fetchone()[0]
    copies = connection.execute("SELECT count(*) FROM member_copies").fetchone()[0]
    unique = connection.execute("SELECT count(*) FROM logical_members WHERE member_type='file'").fetchone()[0]
    repeated_copies = connection.execute(
        "SELECT count(*) FROM member_copies WHERE member_id IN "
        "(SELECT member_id FROM logical_members WHERE copy_count>1)"
    ).fetchone()[0]
    conflicts = connection.execute(
        "SELECT count(*) FROM ("
        "SELECT namespace, member_path FROM logical_members WHERE member_type='file' "
        "GROUP BY namespace, member_path HAVING count(DISTINCT coalesce(size_bytes,-1) || ':' || coalesce(crc32,'')) > 1"
        ")"
    ).fetchone()[0]
    encrypted = connection.execute("SELECT count(*) FROM logical_members WHERE encrypted=1").fetchone()[0]
    nested = connection.execute("SELECT count(*) FROM logical_members WHERE nested_depth>0").fetchone()[0]
    nested_containers = connection.execute(
        "SELECT count(*) FROM logical_members WHERE member_type='file' AND extension='zip' AND nested_depth=0"
    ).fetchone()[0]
    total_bytes = connection.execute(
        "SELECT coalesce(sum(size_bytes),0) FROM logical_members WHERE member_type='file'"
    ).fetchone()[0]
    by_extension = connection.execute(
        "SELECT extension, count(*) AS members FROM logical_members WHERE member_type='file' "
        "GROUP BY extension ORDER BY members DESC, extension"
    ).fetchall()
    return {
        "schema": "clinmaia_archive_inventory",
        "version": 1,
        "created_at_utc": _created_at(),
        "inputs": [_display_path(path) for path in inputs],
        "output": str(output),
        "logical_archives": groups,
        "archive_parts": parts,
        "member_copies": copies,
        "unique_files": unique,
        "unique_payload_files": unique - nested_containers,
        "copies_of_repeated_files": repeated_copies,
        "same_path_conflicts": conflicts,
        "encrypted_members": encrypted,
        "nested_containers": nested_containers,
        "nested_members": nested,
        "uncompressed_bytes_of_unique_files": total_bytes,
        "by_extension": {(row["extension"] or "(none)"): row["members"] for row in by_extension[:50]},
    }


def build_inventory(
    archives: Sequence[Path],
    output: Path,
    *,
    namespaces: Sequence[str] | None = None,
    include_nested: bool = True,
    max_nested_bytes: int = 512 * 1024 * 1024,
    max_depth: int = 2,
) -> dict:
    """List all supplied archives as one collection and write the inventory."""
    if not archives:
        raise ArchiveError("At least one archive is required")
    if namespaces is not None and len(namespaces) != len(archives):
        raise ArchiveError("The number of namespaces must match the number of archives")
    target = output.resolve()
    if target.exists():
        raise FileExistsError(f"Output directory already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.partial-", dir=target.parent))
    database = staging / "inventory.sqlite"
    parts = group_archives(archives)
    namespace_by_path = {
        path.resolve(): namespace for path, namespace in zip(archives, namespaces or [""] * len(archives), strict=True)
    }
    with closing(_connect(database)) as connection:
        for part in parts:
            namespace = namespace_by_path.get(part.path.resolve(), "")
            group_parts = [candidate for candidate in parts if candidate.group == part.group]
            primary_number = -1 if any(candidate.number == -1 for candidate in group_parts) else 1
            if part.total > 1 and part.number != primary_number:
                connection.execute(
                    "INSERT INTO archive_parts "
                    "(archive_group, archive_path, archive_name, part_number, part_count, "
                    "archive_format, status, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        part.group,
                        _display_path(part.path),
                        part.path.name,
                        part.number,
                        part.total,
                        part.archive_format,
                        "continuation",
                        None,
                    ),
                )
                connection.commit()
                continue
            archive_label = part.group if part.total > 1 else _display_path(part.path)
            try:
                if part.total > 1 and part.archive_format in {"zip", "tar", "tar.gz", "tgz"}:
                    ordered = [candidate for candidate in parts if candidate.group == part.group]
                    ordered.sort(key=lambda candidate: candidate.number)
                    with ConcatenatedReader([candidate.path for candidate in ordered]) as combined:
                        members = _iter_zip(combined, 0) if part.archive_format == "zip" else _iter_tar(combined, 0)
                        _record_part(connection, part, members, namespace, archive_label)
                else:
                    members = (
                        _iter_with_nested(part.path, max_nested_bytes, max_depth)
                        if include_nested
                        else _iter_archive(part.path, 0)
                    )
                    _record_part(connection, part, members, namespace, archive_label)
                connection.commit()
            except (ArchiveError, OSError, tarfile.TarError, zipfile.BadZipFile, RuntimeError) as error:
                connection.rollback()
                connection.execute(
                    "INSERT INTO archive_parts "
                    "(archive_group, archive_path, archive_name, part_number, part_count, archive_format, status, error) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'error', ?)",
                    (
                        part.group,
                        _display_path(part.path),
                        part.path.name,
                        part.number,
                        part.total,
                        part.archive_format,
                        f"{type(error).__name__}: {error}",
                    ),
                )
                connection.commit()
        _write_csv(
            staging / "archives.csv",
            connection,
            "SELECT archive_group, part_number, part_count, archive_path, archive_format, status, "
            "member_count, error FROM archive_parts ORDER BY archive_group, part_number, archive_path",
        )
        _write_csv(
            staging / "members.csv",
            connection,
            "SELECT m.namespace, m.member_path, m.member_type, m.extension, m.size_bytes, m.crc32, m.modified_at, "
            "m.encrypted, m.nested_depth, m.copy_count, group_concat(c.archive_path, ' | ') AS archives "
            "FROM logical_members m JOIN member_copies c ON c.member_id=m.member_id "
            "GROUP BY m.member_id ORDER BY m.namespace, m.member_path, m.size_bytes, m.crc32",
        )
        _write_csv(
            staging / "conflicts.csv",
            connection,
            "SELECT namespace, member_path, count(*) AS variants, "
            "group_concat(coalesce(size_bytes,'') || ':' || coalesce(crc32,''), ' | ') AS variant_keys "
            "FROM logical_members WHERE member_type='file' GROUP BY namespace, member_path HAVING variants > 1 "
            "ORDER BY namespace, member_path",
        )
        summary = _summary(connection, archives, target)
        (staging / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    staging.rename(target)
    return summary


def _archive_paths(values: Sequence[str], input_dir: Path | None) -> list[Path]:
    paths = [Path(value) for value in values]
    if input_dir is not None:
        if not input_dir.is_dir():
            raise ArchiveError(f"Input directory does not exist: {input_dir}")
        paths.extend(
            path
            for path in sorted(input_dir.iterdir())
            if path.is_file() and (path.name.lower().endswith(ARCHIVE_SUFFIXES) or _split_spec(path.name) is not None)
        )
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        action="append",
        default=[],
        metavar="PATH",
        help="Archive file. Repeat for each user delivery.",
    )
    parser.add_argument("--input-dir", type=Path, help="Add every archive directly inside this directory")
    parser.add_argument("--namespace", action="append", default=[], help="Optional namespace per --archive")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the inventory")
    parser.add_argument("--no-nested", action="store_true", help="Do not open zip archives nested inside a zip")
    parser.add_argument("--max-nested-mb", type=int, default=512, help="Largest nested zip to read, in MiB")
    parser.add_argument("--max-depth", type=int, default=2, help="Maximum nested zip depth")
    arguments = parser.parse_args(argv)
    if arguments.namespace and arguments.input_dir is not None:
        parser.error("--namespace applies to --archive entries; use one --namespace per archive")
    archives = _archive_paths(arguments.archive, arguments.input_dir)
    summary = build_inventory(
        archives,
        arguments.output,
        namespaces=arguments.namespace or None,
        include_nested=not arguments.no_nested,
        max_nested_bytes=arguments.max_nested_mb * 1024 * 1024,
        max_depth=arguments.max_depth,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
