from typing import Any, cast

from clinmaia.text.continuous import evaluate_snapshots
from clinmaia.text.servers.base import serve


def evaluate(snapshots: dict[str, list[dict]], threshold: float = 0.5, common_only: bool = True) -> dict[Any, Any]:
    return cast(dict[Any, Any], evaluate_snapshots(snapshots, threshold, common_only))


def main():
    serve("Maternal continuous decision", [evaluate])


if __name__ == "__main__":
    main()
