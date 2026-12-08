"""Paired official-F1 comparison of Step-2 arms vs E4 (Kaggle fp16 greedy, dev500 en) and vs the control arm."""
import argparse, json
from pathlib import Path
import numpy as np
from bert_score import score
ap = argparse.ArgumentParser()
ap.add_argument("--mmbert", required=True)
ap.add_argument("--dev", type=Path, required=True, help="English dev JSONL")
ap.add_argument("--greedy", type=Path, required=True, help="E4 greedy predictions")
ap.add_argument("--runs", type=Path, required=True, help="root containing runs/<arm>")
ap.add_argument("arms", nargs="+")
args = ap.parse_args()
mm = args.mmbert
F = lambda c, r: score(c, r, model_type=mm, num_layers=17, batch_size=64, device="cpu")[2].numpy()
rd = lambda p: [json.loads(l) for l in open(p)]
gold = {r["id"]: r["answer"] for r in rd(args.dev)}
sysd = {"E4": args.greedy}
for a in args.arms:
    sysd[a] = args.runs / f"runs/{a}/predictions/arm_{a}/dev_en.jsonl"
P = {k: {r["id"]: r["answer"] for r in rd(v)} for k, v in sysd.items()}
ids = [i for i in P["E4"] if all(i in p for p in P.values())]; G = [gold[i] for i in ids]; print("n", len(ids))
S = {k: F([p[i] for i in ids], G) for k, p in P.items()}
def ci(d):
    g = np.random.default_rng(0); b = [d[g.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return f"{d.mean():+.4f} [{np.percentile(b,2.5):+.4f},{np.percentile(b,97.5):+.4f}]"
for k, s in S.items():
    w = np.mean([len(P[k][i].split()) for i in ids]); print(f"{k:10s} F1 {s.mean():.4f}  words {w:.1f}", "" if k == "E4" else f" vs E4 {ci(s - S['E4'])}" + ("" if k == "C_control" or "C_control" not in S else f"  vs control {ci(s - S['C_control'])}"))
