"""Walk through a saved E4 inference item. Run from the repository root."""

import argparse
import json
import os
from pathlib import Path

from experiments.decoding.mbr import select_candidate
from mmcqa_exp.prompts import p_new
from mmcqa_exp.rp.score import backbone, per_item_f1


FIXTURE = Path(__file__).parent / "demo_data" / "lantern.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, help="Organizer kit checkout for live BERTScore")
    parser.add_argument("--model-dir", type=Path, help="Cached mmBERT snapshot")
    parser.add_argument("--output", type=Path, help="Write the selected answer to a JSONL file")
    args = parser.parse_args()
    if args.model_dir and not args.official:
        parser.error("--model-dir requires --official")
    if args.official and not (args.official / "scorer" / "backbone.py").is_file():
        parser.error("--official must point to an organizer kit with scorer/backbone.py")

    item = json.loads(FIXTURE.read_text(encoding="utf-8"))
    print("1. Input prompt")
    print(p_new(item["question"], item["track"]))

    print("\n2. E4 answer saved from the bf16 run")
    print(item["e4_bf16_answer"])
    if args.official:
        if args.model_dir:
            os.environ["MMCQA_MODEL_DIR"] = str(args.model_dir.resolve())
        score = per_item_f1(backbone(args.official), [item["reference"]], [item["e4_bf16_answer"]])[0]
        print(f"Official one-item BERTScore F1: {score:.4f}")

    print("\n3. Live MBR selection over saved fp16 candidates and cached similarities")
    pick, utilities = select_candidate(item["pairwise_f1"])
    for candidate, utility in zip(item["candidates"], utilities):
        print(f"  {candidate['system']:16} {utility:.4f}")
    selected = item["candidates"][pick]
    print(f"Selected: {selected['system']}")

    row = json.dumps({"id": item["id"], "answer": selected["answer"]}, ensure_ascii=False)
    print("\n4. Submission-shaped row")
    print(row)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(row + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
