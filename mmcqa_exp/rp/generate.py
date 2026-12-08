"""Batched greedy answers (left padding), used during training (dev-mini) and after it (dev500, devtest).

    python -m mmcqa_exp.rp.generate --run-dir R --adapter R/checkpoints/step_02500 --system NAME \
        --split dev --rows 500 --data-dir /workspace/data --media /workspace/data/media

The prompt prefix is built exactly as in training (``sft.collate.prompt_text_for``: chat template with
``add_generation_prompt=True, enable_thinking=False``), images go through the same pixel cap, and the
output goes through the same ``postprocess.finalize`` as every earlier run. Qwen3.5's linear-attention
layers zero padded positions (``apply_mask_to_padding_states``), so left padding gives the same greedy
answers as one-at-a-time generation; ``tests/test_rp_tiny.py`` checks this.

Writes ``predictions/<system>/<split>_<track>.jsonl`` (the layout ``local_analysis.score`` reads) and
``submission/<system>/<split>/prediction_qa_<track>.jsonl`` (official upload format). Resumable per track.
"""

import argparse
import copy
import subprocess
import sys
import time
from pathlib import Path

from .. import prompts, settings as S
from ..postprocess import finalize
from ..util import dump_json, read_jsonl, write_jsonl


def make_items(rows, track, media) -> list:
    return [{"id": r["id"], "track": track, "question": r["question"], "image": str(Path(media) / r["image"]),
             "prompt": prompts.p_new(r["question"], track)} for r in rows]


def left_padding_processor(processor):
    """A copy of the processor that pads on the left (the training collator keeps right padding)."""
    gen = copy.deepcopy(processor)
    gen.tokenizer.padding_side = "left"
    return gen


def eos_ids(model, tokenizer) -> set:
    ids = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    ids = ids if isinstance(ids, (list, tuple)) else [ids]
    ids = {int(i) for i in ids if i is not None}
    for tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0:
            ids.add(tid)
    return ids


def generate_answers(model, gen_processor, items, max_new_tokens=S.QWEN_MAX_NEW_TOKENS, batch_size=32,
                     dtype=None, log_every=0) -> list:
    """Greedy answers for ``items`` (dicts with id, track, question, image, prompt), in input order."""
    import torch
    from PIL import Image
    from ..backends.qwen import inference_context
    from ..sft.collate import prompt_text_for

    device = next(model.parameters()).device
    dtype = dtype or next(model.parameters()).dtype
    tok = gen_processor.tokenizer
    stop = eos_ids(model, tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else min(stop)
    was_training = model.training
    model.eval()
    order = sorted(range(len(items)), key=lambda i: len(items[i]["prompt"]))
    out = [None] * len(items)
    t0 = time.time()
    try:
        for b, start in enumerate(range(0, len(order), batch_size)):
            idx = order[start:start + batch_size]
            images = []
            for i in idx:
                with Image.open(items[i]["image"]) as source:
                    images.append(source.convert("RGB"))
            texts = [prompt_text_for(gen_processor, items[i]["prompt"]) for i in idx]
            enc = gen_processor(text=texts, images=images, padding=True, return_tensors="pt")
            enc = {k: (v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device)) for k, v in enc.items()}
            length = enc["input_ids"].shape[1]
            t_batch = time.time()
            with inference_context(dtype):
                seqs = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                                      pad_token_id=pad_id)
            seconds = (time.time() - t_batch) / len(idx)
            for row, i in enumerate(idx):
                new = seqs[row, length:].tolist()
                cut = next((k for k, t in enumerate(new) if t in stop), None)
                body = new if cut is None else new[:cut]
                hit_cap = cut is None and len(new) >= max_new_tokens
                raw = tok.decode(body, skip_special_tokens=True).strip()
                answer, fallback = finalize(raw, items[i]["question"], hit_cap)
                out[i] = {"id": items[i]["id"], "track": items[i]["track"], "answer": answer, "raw_answer": raw,
                          "fallback_used": fallback, "new_tokens": len(body), "hit_max_new_tokens": hit_cap,
                          "prompt_tokens": int(enc["attention_mask"][row].sum()), "latency_seconds": round(seconds, 3),
                          "error": None}
            if log_every and (b + 1) % log_every == 0:
                done = start + len(idx)
                rate = done / (time.time() - t0)
                print(f"[generate] {done}/{len(items)} items, {rate:.1f} items/s, "
                      f"eta {(len(items) - done) / max(rate, 1e-9) / 60:.1f} min", flush=True)
    finally:
        if was_training:
            model.train()
    return out


def write_outputs(root, system, split, track, items, answers) -> None:
    root = Path(root)
    by_id = {a["id"]: a for a in answers}
    write_jsonl(root / "predictions" / system / f"{split}_{track}.jsonl", (
        {"system": system, "track": track, "split": split, "id": it["id"], "question": it["question"],
         "prompt": it["prompt"], **{k: v for k, v in by_id[it["id"]].items() if k not in ("id", "track")}}
        for it in items))
    write_jsonl(root / "submission" / system / split / f"prediction_qa_{track}.jsonl",
                ({"id": it["id"], "answer": by_id[it["id"]]["answer"], "lang": track} for it in items))


def check_format(official, pred_path, track, ids, work) -> str:
    """Run the organisers' format checker; returns a one-line verdict."""
    checker = Path(official) / "format_checker" / "check_format.py" if official else None
    if not checker or not checker.exists():
        return "format checker not available"
    ids_path = Path(work) / f"ids_{track}.jsonl"
    write_jsonl(ids_path, ({"id": i} for i in ids))
    res = subprocess.run([sys.executable, str(checker), "--pred", str(pred_path), "--lang", track, "--ids",
                          str(ids_path)], capture_output=True, text=True)
    detail = " ".join((res.stdout + res.stderr).split())[-200:]
    return ("OK" if res.returncode == 0 else "FAILED") + " | " + detail


def main(argv=None):
    from .prepare import local_rows
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "devtest"])
    ap.add_argument("--rows", type=int, default=S.EVAL_ROWS, help="first N rows per track (0 = all)")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--media", type=Path, required=True)
    ap.add_argument("--tracks", nargs="*", default=list(S.TRACKS))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--official", type=Path, default=None, help="starter kit clone (format checker)")
    args = ap.parse_args(argv)

    todo = {}
    for t in args.tracks:
        rows = local_rows(args.data_dir, args.split, t)
        rows = rows[:args.rows] if args.rows else rows
        items = make_items(rows, t, args.media)
        done = read_jsonl(args.run_dir / "predictions" / args.system / f"{args.split}_{t}.jsonl")
        if {r["id"] for r in done} >= {it["id"] for it in items}:
            print(f"[generate] {args.system} {args.split}_{t}: already complete", flush=True)
            continue
        todo[t] = items
    if todo:
        import torch
        from peft import PeftModel
        from ..backends.qwen import load_qwen
        torch.backends.cuda.matmul.allow_tf32 = True
        model, processor, dtype = load_qwen(args.four_bit)
        print(f"[generate] attaching adapter {args.adapter}", flush=True)
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
        model.eval()
        gen_proc = left_padding_processor(processor)
        for t, items in todo.items():
            t0 = time.time()
            answers = generate_answers(model, gen_proc, items, S.QWEN_MAX_NEW_TOKENS, args.batch, dtype, log_every=10)
            write_outputs(args.run_dir, args.system, args.split, t, items, answers)
            print(f"[generate] {args.system} {args.split}_{t}: {len(items)} answers in {(time.time() - t0) / 60:.1f} min, "
                  f"fallbacks {sum(a['fallback_used'] for a in answers)}, "
                  f"hit cap {sum(a['hit_max_new_tokens'] for a in answers)}", flush=True)
    report = {}
    for t in args.tracks:
        pred = args.run_dir / "submission" / args.system / args.split / f"prediction_qa_{t}.jsonl"
        ids = [r["id"] for r in read_jsonl(pred)]
        report[t] = check_format(args.official, pred, t, ids, args.run_dir / "logs")
        print(f"[generate] format check {args.split}_{t}: {report[t]}", flush=True)
    dump_json(args.run_dir / "logs" / f"generate_{args.system}_{args.split}.json",
              {"adapter": str(args.adapter), "rows": args.rows, "format_check": report})
    return 0 if all(v.startswith(("OK", "format checker not")) for v in report.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
