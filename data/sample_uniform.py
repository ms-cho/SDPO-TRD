import datasets
import argparse
import pathlib


def split_dataset(json_path: str, output_dir: str, test_size: int = 100, seed: int = 42):
    ds = datasets.load_dataset("json", data_files=json_path, split="train")
    print(f"Loaded {len(ds)} samples from {json_path}")

    # Filter to only keep samples that have a non-empty solution
    ds = ds.filter(lambda ex: ex.get("solution") is not None and ex["solution"].strip() != "")
    print(f"After filtering for solutions: {len(ds)} samples")

    # Split into train/test
    ds = ds.shuffle(seed=seed)
    split_ds = ds.train_test_split(test_size=test_size, seed=seed)
    ds_train = split_ds["train"]
    ds_test = split_ds["test"]

    output_train_path = pathlib.Path(output_dir) / "train.json"
    output_test_path = pathlib.Path(output_dir) / "test.json"

    output_train_path.parent.mkdir(parents=True, exist_ok=True)

    ds_train.to_json(output_train_path)
    ds_test.to_json(output_test_path)

    print(f"Train: {len(ds_train)} samples -> {output_train_path}")
    print(f"Test:  {len(ds_test)} samples -> {output_test_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter samples with solutions and split into train/test.")
    parser.add_argument("--json_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--test_size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    split_dataset(args.json_path, args.output_dir, args.test_size, args.seed)
