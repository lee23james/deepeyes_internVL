#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd


def build_subset(input_dir: Path, output_dir: Path, train_per_file: int, test_per_file: int):
    visual_files = [
        input_dir / "data_0.1.2_visual_toolbox_v2.parquet",
        input_dir / "data_v0.8_visual_toolbox_v2.parquet",
    ]

    train_frames = []
    test_frames = []

    for parquet_path in visual_files:
        if not parquet_path.exists():
            raise FileNotFoundError(f"Missing parquet file: {parquet_path}")

        df = pd.read_parquet(parquet_path)
        if len(df) < train_per_file + test_per_file:
            raise ValueError(
                f"{parquet_path} only has {len(df)} rows, need at least {train_per_file + test_per_file} rows"
            )

        train_frames.append(df.iloc[:train_per_file].copy())
        test_frames.append(df.iloc[train_per_file : train_per_file + test_per_file].copy())

    output_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.concat(train_frames, ignore_index=True)
    test_df = pd.concat(test_frames, ignore_index=True)

    train_path = output_dir / "train.parquet"
    test_path = output_dir / "test.parquet"
    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)

    print(f"Wrote train subset: {train_path} rows={len(train_df)}")
    print(f"Wrote test subset:  {test_path} rows={len(test_df)}")
    print("Train data_source counts:", train_df["data_source"].value_counts().to_dict())
    print("Test data_source counts:", test_df["data_source"].value_counts().to_dict())


def main():
    parser = argparse.ArgumentParser(description="Create a small real DeepEyes debug subset from downloaded parquet files.")
    parser.add_argument("--input_dir", type=Path, default=Path("/hy-tmp/data/DeepEyes-Datasets-47k"))
    parser.add_argument("--output_dir", type=Path, default=Path("/hy-tmp/data/deepeyes_real_debug"))
    parser.add_argument("--train_per_file", type=int, default=4)
    parser.add_argument("--test_per_file", type=int, default=1)
    args = parser.parse_args()

    build_subset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        train_per_file=args.train_per_file,
        test_per_file=args.test_per_file,
    )


if __name__ == "__main__":
    main()
