"""Kaggle arm configuration. Run as a module from the repository root."""
import argparse

from ..continue_on_kaggle import run

ARMS = [
    {"name": "S_mix", "rows": 5000, "extra": "s_mix.jsonl", "steps": 625, "lr": "1e-4", "gpu": 0},
    {"name": "S_big", "rows": 5000, "extra": "s_big.jsonl", "steps": 940, "lr": "1e-4", "gpu": 1},
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(ARMS, commons_images=True, smoke=args.smoke)
