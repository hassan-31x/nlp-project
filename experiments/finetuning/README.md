# Task-specific fine-tuning

The [S1/S2 launcher](qlora.py) calls [the QLoRA trainer](../../mmcqa_exp/sft/train.py). The [E4 trainer](../../mmcqa_exp/rp/train.py) is shared with the continuation and synthetic-data experiments. Open [the E4 configuration](../../mmcqa_exp/rp/config.py) for the one-epoch recipe and [the collator](../../mmcqa_exp/sft/collate.py) for answer-only training labels.

Run the setup and smoke commands below from the repository root on a suitable CUDA machine with PyTorch and the [Qwen requirements](../../requirements/qwen.txt) installed.

    python -m mmcqa_exp.rp.prepare --data-dir data --media data/media
    python -m mmcqa_exp.rp.train --data-dir data --media data/media --run-dir runs/e4-smoke --smoke

The full run uses the same trainer with `--run-dir runs/e4` and the default configuration. The project used an H100 for E4. Checkpoint selection and scoring are separate steps described in the [file guide](../../DEMO_GUIDE.md).
