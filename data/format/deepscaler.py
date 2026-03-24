from datasets import load_dataset, Dataset

from data.format.prompts import PROMPT


def _format_deepscaler(ex) -> dict:
    return {
        "kind": "math",
        "dataset": "deepscaler",
        "description": ex["problem"],
        "problem": ex["problem"],
        "prompt": PROMPT.format(problem=ex["problem"]),
        "answer": str(ex["answer"]),
        "solution": ex.get("solution", ""),
    }


def load_deepscaler() -> Dataset:
    ds = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train")
    return ds.map(_format_deepscaler, remove_columns=ds.column_names, load_from_cache_file=False)
