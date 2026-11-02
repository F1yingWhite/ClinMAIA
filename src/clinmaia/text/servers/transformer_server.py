import os
import sys
from contextlib import redirect_stdout
from functools import lru_cache

from clinmaia.text.servers.base import serve


@lru_cache(maxsize=1)
def predictor():
    from clinmaia.text.inference import load_model

    model = os.environ.get("MATERNAL_MODEL_PATH")
    if not model:
        raise ValueError("Set MATERNAL_MODEL_PATH to the local base model")
    with redirect_stdout(sys.stderr):
        return load_model(model, os.environ.get("MATERNAL_ADAPTER_PATH"), os.environ.get("MATERNAL_LOADER", "vl"))


def predict(task: str, rows: list[dict]) -> dict:
    from clinmaia.text.inference import score_rows
    from clinmaia.text.io import validate_inference_rows

    validate_inference_rows(rows, task)
    with redirect_stdout(sys.stderr):
        model, processor, tokenizer = predictor()
        return {"task": task, "results": score_rows(rows, task, model, processor, tokenizer)}


def main():
    serve("Maternal text inference", [predict])


if __name__ == "__main__":
    main()
