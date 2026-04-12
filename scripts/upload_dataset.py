"""LeRobot データセットを HuggingFace Hub にアップロードするスクリプト.

使用例:
    python scripts/upload_dataset.py ricky0526/pick_orange_teleope_dataset
    python scripts/upload_dataset.py ricky0526/pick_orange_teleope_dataset --tags sim teleop
"""

import argparse
import sys

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    parser = argparse.ArgumentParser(description="Upload LeRobot dataset to HuggingFace Hub")
    parser.add_argument("repo_id", type=str, help="HuggingFace repo ID (e.g. ricky0526/pick_orange_teleope_dataset)")
    parser.add_argument("--tags", nargs="*", default=None, help="Optional tags to add to the dataset")
    args = parser.parse_args()

    print(f"Loading dataset: {args.repo_id}")
    try:
        dataset = LeRobotDataset(args.repo_id)
    except Exception as e:
        print(f"[ERROR] Failed to load dataset: {e}")
        sys.exit(1)

    print(f"  Episodes: {dataset.meta.total_episodes}")
    print(f"  Frames:   {dataset.meta.total_frames}")
    print(f"Uploading to https://huggingface.co/datasets/{args.repo_id} ...")

    dataset.push_to_hub(tags=args.tags)
    print(f"Done! https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
