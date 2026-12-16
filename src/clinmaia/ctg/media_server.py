"""Serve fixed-size CTG transport images from a protected local source tree."""

from __future__ import annotations

import argparse
import io
import socket
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from PIL import Image

ROUTE_PREFIX = "/v1/672x504/"
OUTPUT_SIZE = (672, 504)


class IPv6HTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def _resolve_source(source_root: Path, request_path: str) -> Path:
    path = urlsplit(request_path).path
    if not path.startswith(ROUTE_PREFIX):
        raise FileNotFoundError(path)
    relative = Path(unquote(path.removeprefix(ROUTE_PREFIX)))
    if relative.is_absolute() or ".." in relative.parts:
        raise PermissionError(path)
    source = (source_root / relative).resolve(strict=True)
    if not source.is_relative_to(source_root):
        raise PermissionError(path)
    if source.suffix.lower() != ".png" or not source.is_file():
        raise FileNotFoundError(path)
    return source


def _render_png(source: Path) -> bytes:
    with Image.open(source) as image:
        resized = image.resize(OUTPUT_SIZE, Image.Resampling.LANCZOS)
        payload = io.BytesIO()
        resized.save(payload, format="PNG", compress_level=1)
    return payload.getvalue()


def make_handler(source_root: Path) -> type[BaseHTTPRequestHandler]:
    @lru_cache(maxsize=256)
    def cached_render(source: str) -> bytes:
        return _render_png(Path(source))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            try:
                source = _resolve_source(source_root, self.path)
            except PermissionError:
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            except (OSError, ValueError):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            payload = cached_render(source.as_posix())
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "private, max-age=86400, immutable")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    return Handler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.bind not in {"127.0.0.1", "::1"}:
        raise SystemExit("The CTG media server may bind only to a loopback address")
    source_root = args.source_root.expanduser().resolve(strict=True)
    if not source_root.is_dir():
        raise SystemExit("--source-root must be a directory")
    server_class = IPv6HTTPServer if args.bind == "::1" else ThreadingHTTPServer
    server = server_class((args.bind, args.port), make_handler(source_root))
    print(f"Serving {ROUTE_PREFIX} from {source_root} on {args.bind}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
