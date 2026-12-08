"""Download everything the run needs, once, at pinned revisions (idempotent).

    python -m mmcqa_exp.rp.prepare --data-dir /workspace/data --media /workspace/data/media [--devtest]

Writes ``<data-dir>/rows/{split}_{track}.jsonl`` (local copies, so training and the scorer venv never need
the Hub), unpacks the images the rows reference under ``--media``, pre-downloads the Qwen3.5-4B and
mmBERT snapshots into the HF cache, and records their paths in ``<data-dir>/paths.json``.
"""

import argparse
import sys
import time
from pathlib import Path

from .. import data, settings as S
from ..util import dump_json, free_disk_gb, read_jsonl, write_jsonl

MMBERT_REPO = "jhu-clsp/mmBERT-base"
MMBERT_REVISION = "c5955035435e2bf121cde7f3c8863ef52ff35d82"      # the scorer's HUB_REVISION


def rows_path(data_dir, split, track) -> Path:
    return Path(data_dir) / "rows" / f"{split}_{track}.jsonl"


def local_rows(data_dir, split, track) -> list:
    """Rows from the local copy if present, else from the Hub (pinned revision)."""
    path = rows_path(data_dir, split, track) if data_dir else None
    if path and path.exists():
        return read_jsonl(path)
    return data.load_rows(split, track)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--media", type=Path, required=True)
    ap.add_argument("--devtest", action="store_true", help="also fetch devtest rows and images")
    ap.add_argument("--skip-models", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    splits = ["train", "dev"] + (["devtest"] if args.devtest else [])
    for split in splits:
        rows = {}
        for t in S.TRACKS:
            path = rows_path(args.data_dir, split, t)
            if not path.exists():
                write_jsonl(path, data.load_rows(split, t))
            rows[t] = read_jsonl(path)
        data.check_shared_ids(rows)
        counts = {t: len(r) for t, r in rows.items()}
        missing_answers = sum(1 for r in rows.values() for x in r if split != "devtest" and not x.get("answer"))
        print(f"[prepare] {split}: rows {counts}, rows without answer {missing_answers}", flush=True)
        data.fetch_images(split, args.media, data.images_needed(rows))
    paths = {"media": str(args.media), "rows": str(args.data_dir / "rows"), "splits": splits}
    if not args.skip_models:
        from huggingface_hub import snapshot_download
        print(f"[prepare] downloading {S.QWEN_REPO}@{S.QWEN_REVISION[:8]}", flush=True)
        paths["qwen"] = snapshot_download(S.QWEN_REPO, revision=S.QWEN_REVISION)
        print(f"[prepare] downloading {MMBERT_REPO}@{MMBERT_REVISION[:8]}", flush=True)
        paths["mmbert"] = snapshot_download(MMBERT_REPO, revision=MMBERT_REVISION)
    dump_json(args.data_dir / "paths.json", paths)
    print(f"[prepare] done in {(time.time() - t0) / 60:.1f} min; free disk {free_disk_gb(args.data_dir):.1f} GB",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
