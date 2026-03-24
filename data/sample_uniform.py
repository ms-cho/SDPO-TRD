import datasets
import argparse
import pathlib


def sample_and_split(json_path: str, output_dir: str, num_samples: int = 10000, test_ratio: float = 0.1, seed: int = 42):
    ds = datasets.load_dataset("json", data_files=json_path, split="train")

    # Uniformly sample num_samples from the full dataset
    ds = ds.shuffle(seed=seed).select(range(min(num_samples, len(ds))))
    print(f"Sampled {len(ds)} from {json_path}")

    # Split into train/test
    split_ds = ds.train_test_split(test_size=test_ratio, seed=seed)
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
    parser = argparse.ArgumentParser(description="Uniformly sample from a dataset and split into train/test.")
    parser.add_argument("--json_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    sample_and_split(args.json_path, args.output_dir, args.num_samples, args.test_ratio, args.seed)
