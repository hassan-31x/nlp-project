"""Kaggle arm configuration. Run as a module from the repository root."""
import argparse

from ..continue_on_kaggle import run

ARMS = [
    {"name": "C_control", "rows": 0, "extra": "", "steps": 625, "lr": "1e-4", "gpu": 0},
    {"name": "A1_raft", "rows": 5000, "extra": "a1_raft.jsonl", "steps": 625, "lr": "1e-4", "gpu": 1},
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(ARMS, commons_images=False, smoke=args.smoke)
