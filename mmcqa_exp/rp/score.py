"""Official scoring on the pod. Runs in the scorer venv (torch 2.6 CPU + transformers 4.57.6 + bert_score,
the leaderboard's versions), never in the training environment, and never on the GPU.

    python -m mmcqa_exp.rp.score watch  --run-dir R --data-dir D --official O     # during training
    python -m mmcqa_exp.rp.score select --run-dir R                              # best checkpoint by dev-mini F1
    python -m mmcqa_exp.rp.score final  --run-dir R --data-dir D --official O --system NAME [--ref ref.json]

Needs ``MMCQA_MODEL_DIR`` = the mmBERT snapshot (run.sh sets it from data/paths.json). Per-item F1 is the
scorer's own BERTScorer on the scorer's own ``_clean``; ``final`` also runs ``backbone.evaluate`` per track
and asserts that the per-item mean equals the official F1.
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

from ..util import dump_json, read_jsonl, write_jsonl

TRACKS = ("en", "msa", "arz", "ajp")
_BACKBONE = None


def backbone(official):
    global _BACKBONE
    if _BACKBONE is None:
        sys.path.insert(0, str(Path(official) / "scorer"))
        import backbone as bb
        _BACKBONE = bb
    return _BACKBONE


def gold(data_dir, split="dev") -> dict:
    return {t: {r["id"]: r for r in read_jsonl(Path(data_dir) / "rows" / f"{split}_{t}.jsonl")} for t in TRACKS}


def per_item_f1(bb, refs, cands) -> list:
    refs = [bb._clean(r) for r in refs]
    cands = [bb._clean(c) for c in cands]
    nz = [k for k, c in enumerate(cands) if c]
    f1 = [0.0] * len(cands)
    if nz:
        _, _, f = bb.get_scorer().score([cands[k] for k in nz], [refs[k] for k in nz], verbose=False,
                                        batch_size=bb.BATCH_SIZE)
        for j, k in enumerate(nz):
            f1[k] = float(f[j])
    return f1


def score_answers(bb, gold_by, answers_by_track) -> dict:
    """``answers_by_track[t] = [{id, answer}, ...]`` -> per-track mean F1, macro, words, per-item list."""
    out, items = {}, []
    for t, rows in answers_by_track.items():
        refs = [gold_by[t][r["id"]]["answer"] for r in rows]
        f1 = per_item_f1(bb, refs, [r["answer"] for r in rows])
        out[t] = sum(f1) / max(len(f1), 1)
        out[f"words_{t}"] = sum(len(r["answer"].split()) for r in rows) / max(len(rows), 1)
        items += [{"track": t, "id": r["id"], "f1": f} for r, f in zip(rows, f1)]
    present = [t for t in TRACKS if t in answers_by_track]
    out["macro"] = sum(out[t] for t in present) / len(present)
    return {"scores": out, "items": items}


# ----------------------------------------------------------------------------- watch (during training)
def rebuild_devmini_csv(run) -> list:
    rows = []
    for d in sorted((run / "evals" / "devmini").glob("step_*")):
        if (d / "scores.json").exists():
            s = json.loads((d / "scores.json").read_text())
            rows.append({"step": s["step"], **{k: round(v, 5) for k, v in s["scores"].items()}})
    if rows:
        fields = ["step", "macro", *TRACKS, *[f"words_{t}" for t in TRACKS]]
        path = run / "metrics" / "devmini.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    return rows


def watch(args) -> int:
    run = args.run_dir
    bb = backbone(args.official)
    gold_by = gold(args.data_dir)
    print(f"[score] watching {run / 'evals' / 'devmini'}", flush=True)
    idle_after_done = 0
    while True:
        pending = [d for d in sorted((run / "evals" / "devmini").glob("step_*"))
                   if (d / "COMPLETE").exists() and not (d / "scores.json").exists()]
        for d in pending:
            try:
                meta = json.loads((d / "COMPLETE").read_text())
                answers = {t: read_jsonl(d / f"dev_{t}.jsonl") for t in TRACKS if (d / f"dev_{t}.jsonl").exists()}
                t0 = time.time()
                res = score_answers(bb, gold_by, answers)
                write_jsonl(d / "per_item.jsonl", res["items"])
                dump_json(d / "scores.json", {"step": meta["step"], "scores": res["scores"], "adapter": meta["adapter"]})
                s = res["scores"]
                print(f"[score] dev-mini step {meta['step']}: macro {s['macro']:.4f} | "
                      + " ".join(f"{t} {s[t]:.4f}" for t in answers) + f" ({time.time() - t0:.0f}s)", flush=True)
            except Exception as exc:                  # a folder being rewritten after a resume: retry later
                print(f"[score] {d.name}: {type(exc).__name__}: {exc}; will retry", flush=True)
        rebuild_devmini_csv(run)
        finished = any((run / f).exists() for f in ("train_done.json", "train_failed.json", "train_aborted.json",
                                                      "train_interrupted.json"))
        if args.once or (finished and not pending):
            idle_after_done += 1
            if args.once or idle_after_done >= 2:     # one more pass after the trainer's last write
                return 0
        time.sleep(args.interval)


# ----------------------------------------------------------------------------- select
def select(args) -> int:
    run = args.run_dir
    rows = rebuild_devmini_csv(run)
    done = json.loads((run / "train_done.json").read_text())
    final = Path(done["final_adapter"])
    if not rows:
        choice = {"step": done["steps"], "adapter": str(final), "reason": "no dev-mini scores; using the final adapter"}
    else:
        best = max(rows, key=lambda r: (round(r["macro"], 4), r["step"]))     # ties -> later step
        choice = {"step": best["step"], "adapter": str(run / "checkpoints" / f"step_{best['step']:05d}"),
                  "devmini_macro": best["macro"], "final_step": done["steps"],
                  "final_devmini_macro": next((r["macro"] for r in rows if r["step"] == done["steps"]), None),
                  "reason": "highest dev-mini macro F1 (ties go to the later step)"}
    dump_json(run / "selected.json", choice)
    print(f"[score] selected checkpoint: step {choice['step']} ({choice['reason']})", flush=True)
    return 0


# ----------------------------------------------------------------------------- final report
def paired(deltas_by_id, n_boot=2000, seed=0):
    ids = sorted(deltas_by_id)
    vals = [deltas_by_id[i] for i in ids]
    mean = sum(vals) / len(vals)
    rng = random.Random(seed)
    boots = sorted(sum(vals[rng.randrange(len(vals))] for _ in vals) / len(vals) for _ in range(n_boot))
    return mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def final(args) -> int:
    run, system = args.run_dir, args.system
    bb = backbone(args.official)
    gold_by = gold(args.data_dir)
    ids = [r["id"] for r in read_jsonl(Path(args.data_dir) / "rows" / "dev_en.jsonl")][:args.rows]
    official, items = {}, []
    files = run / "scoring"
    for t in TRACKS:
        pred = {r["id"]: r for r in read_jsonl(run / "predictions" / system / f"dev_{t}.jsonl")}
        missing = [i for i in ids if i not in pred]
        if missing:
            raise SystemExit(f"{system}/dev_{t}: {len(missing)} of {len(ids)} ids missing")
        gpath, ppath = files / f"gold_{t}.jsonl", files / f"{system}_{t}.jsonl"
        write_jsonl(gpath, ({"id": i, "answer": {t: gold_by[t][i]["answer"]}} for i in ids))
        write_jsonl(ppath, ({"id": i, "answer": pred[i]["answer"]} for i in ids))
        res = bb.evaluate(str(gpath), str(ppath), "dev", submission_metadata=[{"name": "Language", "value": t}])
        official[t] = res["submission_result"]
        f1 = per_item_f1(bb, [gold_by[t][i]["answer"] for i in ids], [pred[i]["answer"] for i in ids])
        mean = sum(f1) / len(f1)
        assert abs(mean - official[t]["BERTScore-F1"]) < 1e-4, (t, mean, official[t]["BERTScore-F1"])
        for i, f in zip(ids, f1):
            items.append({"system": system, "track": t, "id": i, "mm_f1": f, "prediction": pred[i]["answer"],
                          "words": len(pred[i]["answer"].split()), "fallback_used": pred[i].get("fallback_used"),
                          "hit_max_new_tokens": pred[i].get("hit_max_new_tokens")})
        print(f"[score] {system} {t}: F1 {official[t]['BERTScore-F1']:.4f} BLEU {official[t]['BLEU']:.2f} "
              f"ROUGE-L {official[t]['ROUGE-L']:.4f}", flush=True)
    write_jsonl(run / "metrics" / f"{system}_dev{args.rows}_per_item.jsonl", items)
    macro = sum(official[t]["BERTScore-F1"] for t in TRACKS) / len(TRACKS)
    report = {"system": system, "rows_per_track": args.rows, "macro_f1": macro, "official": official,
              "words": {t: sum(x["words"] for x in items if x["track"] == t) / len(ids) for t in TRACKS},
              "fallbacks": sum(1 for x in items if x["fallback_used"]),
              "hit_max_new_tokens": sum(1 for x in items if x["hit_max_new_tokens"])}
    if args.ref and Path(args.ref).exists():
        ref = json.loads(Path(args.ref).read_text())       # {"name": ..., "f1": {track: {id: f1}}}
        mine = {(x["track"], x["id"]): x["mm_f1"] for x in items}
        comp = {}
        for t in TRACKS:
            d = {i: mine[(t, i)] - ref["f1"][t][i] for i in ids if i in ref["f1"].get(t, {})}
            if d:
                m, lo, hi = paired(d)
                comp[t] = {"ref": sum(ref["f1"][t][i] for i in d) / len(d), "delta": m, "ci95": [lo, hi], "n": len(d)}
        by_id = {}
        for t in TRACKS:
            for i in ids:
                if i in ref["f1"].get(t, {}):
                    by_id.setdefault(i, []).append(mine[(t, i)] - ref["f1"][t][i])
        if by_id:
            m, lo, hi = paired({i: sum(v) / len(v) for i, v in by_id.items()})
            comp["macro"] = {"ref": sum(c["ref"] for c in comp.values()) / len(comp), "delta": m, "ci95": [lo, hi],
                             "n": len(by_id)}
        report["vs_reference"] = {"name": ref.get("name"), **comp}
    dump_json(run / f"report_{system}.json", report)
    write_markdown(run, system, report, args.rows)
    print(f"[score] {system} dev{args.rows} macro F1 {macro:.4f}"
          + (f" | vs {report['vs_reference']['name']}: {report['vs_reference']['macro']['delta']:+.4f} "
             f"[{report['vs_reference']['macro']['ci95'][0]:+.4f}, {report['vs_reference']['macro']['ci95'][1]:+.4f}]"
             if report.get("vs_reference", {}).get("macro") else ""), flush=True)
    return 0


def read_csv(path) -> list:
    return list(csv.DictReader(open(path))) if Path(path).exists() else []


def write_markdown(run, system, report, rows) -> None:
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    done = json.loads((run / "train_done.json").read_text()) if (run / "train_done.json").exists() else {}
    sel = json.loads((run / "selected.json").read_text()) if (run / "selected.json").exists() else {}
    L = [f"# {system}: fine-tune report", ""]
    c = cfg.get("config", {})
    if c:
        L += ["## Configuration", "",
              f"LoRA r{c['lora_r']} alpha {c['lora_alpha']} dropout {c['lora_dropout']}, lr {c['lr']}, warmup {c['warmup_ratio']}, "
              f"cosine, effective batch {c['effective_batch']}, {c['epochs']} epoch(s), {'NF4' if c['four_bit'] else 'bf16'} base, "
              f"seed {c['seed']}. Train hash `{cfg.get('train_hash')}`. Kernels: {cfg.get('kernels')}.", ""]
    if done:
        s = done.get("sizing", {})
        L += ["## Training", "",
              f"{done['steps']} steps ({done['epochs']} epochs), {done['hours']} h"
              + (f", about ${done['cost_usd']}" if done.get("cost_usd") else "")
              + f"; micro-batch {s.get('micro_batch')} x {s.get('accum')}, gradient checkpointing {s.get('checkpointing')}, "
              f"{s.get('sec_per_step', 0):.2f} s/step at probe; peak memory {done.get('peak_mem_gb')} GB.", ""]
    ev = read_csv(run / "metrics" / "eval_loss.csv")
    if ev:
        keys = [k for k in ev[0] if k != "step"]
        L += ["## Eval loss (dev rows 900-949)", "", "| step | " + " | ".join(keys) + " |",
              "|---" * (len(keys) + 1) + "|"]
        L += ["| " + " | ".join([r["step"]] + [r[k] for k in keys]) + " |" for r in ev] + [""]
    dm = read_csv(run / "metrics" / "devmini.csv")
    if dm:
        L += ["## Dev-mini official F1 per checkpoint (dev rows 500-599, 100 per track)", "",
              "| step | macro | en | msa | arz | ajp | words en |", "|---|---|---|---|---|---|---|"]
        L += [f"| {r['step']} | {float(r['macro']):.4f} | " + " | ".join(f"{float(r[t]):.4f}" for t in TRACKS)
              + f" | {float(r['words_en']):.1f} |" for r in dm] + [""]
    if sel:
        L += [f"Selected checkpoint: **step {sel['step']}** ({sel['reason']}).", ""]
    o = report["official"]
    L += [f"## Dev{rows} official result (first {rows} dev items per track)", "",
          "| track | BERTScore-F1 | P | R | BLEU | ROUGE-L | words |", "|---|---|---|---|---|---|---|"]
    L += [f"| {t} | {o[t]['BERTScore-F1']:.4f} | {o[t]['BERTScore-P']:.4f} | {o[t]['BERTScore-R']:.4f} | "
          f"{o[t]['BLEU']:.2f} | {o[t]['ROUGE-L']:.4f} | {report['words'][t]:.1f} |" for t in TRACKS]
    L += [f"| **macro** | **{report['macro_f1']:.4f}** | | | | | |", "",
          f"Fallback answers: {report['fallbacks']}; answers cut at the token cap: {report['hit_max_new_tokens']}.", ""]
    vs = report.get("vs_reference")
    if vs:
        L += [f"## Paired comparison with {vs['name']} (same items, 95% bootstrap CI)", "",
              "| track | reference | this run | delta | 95% CI |", "|---|---|---|---|---|"]
        for t in [*TRACKS, "macro"]:
            if t in vs:
                v = vs[t]
                mine = report["macro_f1"] if t == "macro" else o[t]["BERTScore-F1"]
                L.append(f"| {t} | {v['ref']:.4f} | {mine:.4f} | {v['delta']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] |")
        L.append("")
    (run / f"report_{system}.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("watch")
    w.add_argument("--run-dir", type=Path, required=True)
    w.add_argument("--data-dir", type=Path, required=True)
    w.add_argument("--official", type=Path, required=True)
    w.add_argument("--interval", type=float, default=30)
    w.add_argument("--once", action="store_true")
    s = sub.add_parser("select")
    s.add_argument("--run-dir", type=Path, required=True)
    f = sub.add_parser("final")
    f.add_argument("--run-dir", type=Path, required=True)
    f.add_argument("--data-dir", type=Path, required=True)
    f.add_argument("--official", type=Path, required=True)
    f.add_argument("--system", required=True)
    f.add_argument("--rows", type=int, default=500)
    f.add_argument("--ref", type=Path, default=None, help="reference per-item F1 json (e.g. ref/sft_S2_dev500_f1.json)")
    args = ap.parse_args(argv)
    return {"watch": watch, "select": select, "final": final}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
