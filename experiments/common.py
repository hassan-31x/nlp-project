"""Shared plumbing for the base-model test runs (Kaggle side).

Every experiment builds a list of fully rendered jobs (one per system x track x item), runs them through the
existing multi-GPU worker pipeline (``mmcqa_exp``) as ONE combined plan (so each worker loads the model once),
and then splits the answers back into one ``predictions/<system>/dev_<track>.jsonl`` per system. That layout is
what ``mmcqa-experiments/local_analysis`` already scores.
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from mmcqa_exp import data, launcher, settings as S
from mmcqa_exp.merge import latest_answers
from mmcqa_exp.postprocess import finalize
from mmcqa_exp.util import dump_json, environment, hours_since, read_jsonl, utc_now, write_jsonl

TRACKS = S.TRACKS
ARABIC = ("msa", "arz", "ajp")
DEFAULT_ROWS = 150                        # items per track: the first 150 dev rows (inside dev500, so qwen_z1 exists)


@dataclass
class Ctx:
    name: str
    work: Path
    media: Path
    rows: int
    deadline: float
    gpus: list
    workers_per_gpu: int
    t0: float = field(default_factory=time.time)
    eval_set: dict = field(default_factory=dict)


def parse(name, argv=None, default_budget=4.0, default_rows=DEFAULT_ROWS, extra=None):
    ap = argparse.ArgumentParser(prog=name)
    ap.add_argument("--workdir", type=Path, default=Path("/kaggle/working/results"))
    ap.add_argument("--media", type=Path, default=None)
    ap.add_argument("--rows", type=int, default=default_rows, help="items per track (first N dev rows)")
    ap.add_argument("--budget-hours", type=float, default=default_budget)
    ap.add_argument("--workers-per-gpu", type=int, default=S.WORKERS_PER_GPU["qwen"])
    if extra:
        extra(ap)
    return ap.parse_args(argv)


def start(name, args, fetch_dev_images=True) -> Ctx:
    t0 = time.time()
    work = args.workdir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    media = args.media or S.kaggle_media_dir()
    gpus = launcher.list_gpu_indices() or ([0] if os.environ.get("BMT_FAKE_GPUS") else [])
    if not gpus:
        raise SystemExit("No GPU found. On Kaggle: Settings -> Accelerator -> GPU T4 x2.")
    ctx = Ctx(name=name, work=work, media=media, rows=args.rows, gpus=gpus, workers_per_gpu=args.workers_per_gpu,
              deadline=t0 + args.budget_hours * 3600 - S.FINAL_RESERVE_MINUTES * 60, t0=t0)
    ctx.eval_set = data.eval_rows(n=args.rows)
    if fetch_dev_images:
        data.fetch_images("dev", media, data.images_needed(ctx.eval_set))
    dump_json(work / "logs" / f"{name}_run_config.json", {
        "started_utc": utc_now(), "args": {k: str(v) for k, v in vars(args).items()}, "gpus": gpus,
        "dataset_revision": S.DATASET_REVISION, "model": [S.QWEN_REPO, S.QWEN_REVISION],
        "qwen_max_pixels": S.QWEN_MAX_PIXELS, "environment": environment()})
    print(f"[{name}] {args.rows} items/track on {len(gpus)} GPU(s), {args.workers_per_gpu} worker(s) per GPU", flush=True)
    return ctx


# ----------------------------------------------------------------------------- jobs
def make_job(system, track, row, prompt, *, gen=None, max_new_tokens=S.QWEN_MAX_NEW_TOKENS, do_sample=False,
             temperature=None, top_p=None, seed=None, meta=None, adapter=None) -> dict:
    return {"key": f"{system}|{track}|{row['id']}", "stage": system, "system": system, "split": "dev",
            "track": track, "id": row["id"], "image": row["image"], "question": row["question"], "prompt": prompt,
            "backend": os.environ.get("BMT_BACKEND", "qwen"), "adapter": adapter, "max_new_tokens": max_new_tokens, "do_sample": do_sample,
            "temperature": temperature, "top_p": top_p, "seed": seed, "meta": meta or {}, "gen": gen or {}}


def order_jobs(jobs, eval_set) -> list:
    """Item-major order, so a time-limited run has the same items answered by every system."""
    position = {t: {r["id"]: i for i, r in enumerate(rows)} for t, rows in eval_set.items()}
    systems = list(dict.fromkeys(j["system"] for j in jobs))
    return sorted(jobs, key=lambda j: (position[j["track"]][j["id"]], S.TRACKS.index(j["track"]),
                                       systems.index(j["system"])))


def run_jobs(ctx: Ctx, plan_name: str, jobs: list) -> dict:
    """Run a combined plan on all GPUs, then merge per system. Returns per-system status."""
    jobs = order_jobs(jobs, ctx.eval_set)
    keys = [j["key"] for j in jobs]
    assert len(keys) == len(set(keys)), "duplicate job keys"
    plan_path = ctx.work / "plan" / f"{plan_name}.jsonl"
    write_jsonl(plan_path, jobs)
    print(f"[{ctx.name}] plan '{plan_name}': {len(jobs)} jobs, systems: "
          f"{sorted({j['system'] for j in jobs})}", flush=True)
    res = launcher.run_stage(ctx.work, plan_name, sys.executable, ctx.gpus, ctx.workers_per_gpu, ctx.deadline, ctx.media)
    status = merge_systems(ctx.work, plan_name, jobs)
    dump_json(ctx.work / "logs" / f"{plan_name}_status.json", {"run": res, "systems": status})
    print(f"[{ctx.name}] '{plan_name}' answered {res['answered']}/{res['planned']} in {res['wall_seconds'] / 60:.1f} min",
          flush=True)
    return status


def prediction_row(system, track, split, rid, question, answer, **extra) -> dict:
    row = {"system": system, "track": track, "split": split, "id": rid, "question": question, "answer": answer}
    row.update(extra)
    return row


def merge_systems(work, plan_name, jobs) -> dict:
    """One ``predictions/<system>/dev_<track>.jsonl`` per system (plus ``<system>_s<k>`` for multi-sample jobs)."""
    work = Path(work)
    answers = latest_answers(work / "raw" / plan_name)
    status = {}
    by_key = {}
    for j in jobs:
        by_key.setdefault((j["system"], j["track"]), []).append(j)
    for (system, track), group in sorted(by_key.items()):
        rows, sample_rows = [], {}
        for j in group:
            a = answers.get(j["key"])
            if a is None:
                continue
            rows.append({"system": system, "track": track, "split": j["split"], "id": j["id"],
                         "question": j["question"], "answer": a["answer"], "raw_answer": a["raw_answer"],
                         "fallback_used": a["fallback_used"], "error": a["error"],
                         "latency_seconds": a["latency_seconds"], "new_tokens": a["new_tokens"],
                         "prompt_tokens": a["prompt_tokens"], "hit_max_new_tokens": a["hit_max_new_tokens"],
                         "mean_logprob": a["mean_logprob"], "prompt": j["prompt"], "meta": j["meta"],
                         "alternatives": a.get("alternatives")})
            for k, alt in enumerate(a.get("alternatives") or []):
                clean, fb = finalize(alt, j["question"])
                sample_rows.setdefault(k, []).append({"system": f"{system}_s{k}", "track": track, "split": j["split"],
                                                      "id": j["id"], "question": j["question"], "answer": clean,
                                                      "fallback_used": fb})
        write_jsonl(work / "predictions" / system / f"dev_{track}.jsonl", rows)
        for k, srows in sample_rows.items():
            write_jsonl(work / "predictions" / f"{system}_s{k}" / f"dev_{track}.jsonl", srows)
        lat = [r["latency_seconds"] for r in rows if r["latency_seconds"] is not None]
        status[f"{system}|{track}"] = {
            "planned": len(group), "answered": len(rows), "errors": sum(1 for r in rows if r["error"]),
            "fallbacks": sum(1 for r in rows if r["fallback_used"]),
            "mean_words": round(sum(len(r["answer"].split()) for r in rows) / max(len(rows), 1), 1),
            "mean_latency": round(sum(lat) / len(lat), 2) if lat else None}
    return status


def write_text_predictions(work, system, track, items, split="dev") -> None:
    """``items``: dicts with id, question, answer (+ optional extras) for a system produced outside the worker pipeline."""
    write_jsonl(Path(work) / "predictions" / system / f"{split}_{track}.jsonl",
                (prediction_row(system, track, split, it["id"], it.get("question", ""), it["answer"],
                                **{k: v for k, v in it.items() if k not in ("id", "question", "answer")})
                 for it in items))


def finish(ctx: Ctx, status: dict) -> None:
    dump_json(ctx.work / "logs" / f"{ctx.name}_completion.json", {"hours": round(hours_since(ctx.t0), 2), "status": status})
    print(f"\n[{ctx.name}] finished in {hours_since(ctx.t0):.2f} h", flush=True)
    for key, st in sorted(status.items()):
        print(f"  {key:34} {st['answered']}/{st['planned']} errors={st['errors']} fallbacks={st['fallbacks']} "
              f"words={st['mean_words']} latency={st['mean_latency']}s", flush=True)


def load_inputs_file(name) -> list:
    """Files shipped inside the code dataset (``inputs/``)."""
    here = Path(__file__).resolve().parents[1] / "inputs" / name
    if not here.exists():
        import glob
        hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
        if not hits:
            raise SystemExit(f"{name} not found (looked in {here} and /kaggle/input)")
        here = Path(hits[0])
    return read_jsonl(here)


def smoke_ok(status: dict) -> None:
    """Fail the notebook early if a smoke run produced errors or fallbacks."""
    bad = {k: v for k, v in status.items() if v["errors"] or v["answered"] != v["planned"]}
    if bad:
        raise SystemExit(f"smoke run problems: {json.dumps(bad)[:800]}")


def stage_adapter(ctx: Ctx, name="S2") -> str:
    """Copy the LoRA adapter shipped as a Kaggle dataset into ``<workdir>/adapters/<name>`` (where the worker looks)."""
    import glob
    import shutil
    dest = ctx.work / "adapters" / name
    if (dest / "adapter_config.json").exists():
        return f"adapters/{name}"
    hits = glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
    if not hits:
        if os.environ.get("BMT_BACKEND") == "fake":
            return f"adapters/{name}"
        raise SystemExit("adapter dataset not attached (no adapter_config.json under /kaggle/input)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(Path(hits[0]).parent, dest, dirs_exist_ok=True)
    print(f"[adapter] staged {hits[0]} -> {dest}", flush=True)
    return f"adapters/{name}"
