import datasets
import argparse
import pathlib


def filter_and_split(json_path: str, output_dir: str, test_ratio: float = 0.1, seed: int = 42):
    ds = datasets.load_dataset("json", data_files=json_path, split="train")
    print(f"Loaded {len(ds)} samples from {json_path}")

    # Filter to only entries with non-empty solution
    ds = ds.filter(lambda ex: ex.get("solution") is not None and ex["solution"].strip() != "")
    print(f"After filtering for solution: {len(ds)} samples")

    # Shuffle and split into train/test
    ds = ds.shuffle(seed=seed)
    split_ds = ds.train_test_split(test_size=test_ratio, seed=seed)
    ds_train = split_ds["train"]
    ds_test = split_ds["test"]

    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ds_train.to_json(output_dir / "train.json")
    ds_test.to_json(output_dir / "test.json")

    print(f"Train: {len(ds_train)} samples -> {output_dir / 'train.json'}")
    print(f"Test:  {len(ds_test)} samples -> {output_dir / 'test.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter dataset to entries with solutions, then split into train/test.")
    parser.add_argument("--json_path", type=str, default="datasets/deepscaler/all.json")
    parser.add_argument("--output_dir", type=str, default="datasets/deepscaler_with_solution")
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    filter_and_split(args.json_path, args.output_dir, args.test_ratio, args.seed)
