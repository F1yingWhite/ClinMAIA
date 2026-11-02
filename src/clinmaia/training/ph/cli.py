"""Train the final pH model from reviewed private inputs."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", required=True, type=Path, help="Private reviewed datasets and model references")
    parser.add_argument("--output-root", required=True, type=Path, help="Separate directory for this run")
    parser.add_argument("--device", default="cuda", help="cpu, cuda, or cuda:<index>")
    args = parser.parse_args(argv)
    from .train import train

    train(asset_root=args.asset_root, output_root=args.output_root, device=args.device)


if __name__ == "__main__":
    main()
