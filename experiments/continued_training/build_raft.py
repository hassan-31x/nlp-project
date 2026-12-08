"""A1 (RAFT) data: from E4's greedy + 8 samples on English TRAIN items (Kaggle kernel bmt-raft-en), keep the sample closest to gold.
Selection = official BERTScore F1 to the gold answer; keep an item only if best sample beats greedy by --margin and its length is within
0.5x-2x of gold. Output arms/a1_raft.jsonl rows {id,track,image,question,answer} (answer = best sample) + stats."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from bert_score import score
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--pool", type=Path, required=True, help="root with e4_greedy and sample prediction folders"); ap.add_argument("--mmbert", required=True); ap.add_argument("--margin", type=float, default=0.01)
ap.add_argument("--out", default="arms/a1_raft.jsonl"); args = ap.parse_args()
from mmcqa_exp import data
mm = args.mmbert
F = lambda c, r: score(c, r, model_type=mm, num_layers=17, batch_size=64, device="cpu")[2].numpy()
rd = lambda p: [json.loads(l) for l in open(p)]
P = args.pool
sysn = ["e4_greedy"] + [f"e4_samp8_s{k}" for k in range(8)]
pr = {s: {r["id"]: r["answer"] for r in rd(P / s / "dev_en.jsonl")} for s in sysn}     # merge names files dev_<track> whatever the split
train = {r["id"]: r for r in data.load_rows("train", "en")}
ids = [i for i in pr["e4_greedy"] if all(i in pr[s] for s in sysn) and i in train]
C = [[pr[s][i] for s in sysn] for i in ids]; G = [train[i]["answer"] for i in ids]; K = len(sysn)
sc = F([c for row in C for c in row], [g for g in G for _ in range(K)]).reshape(len(ids), K)
best = sc[:, 1:].argmax(1) + 1; bs = sc[np.arange(len(ids)), best]; gr = sc[:, 0]
gl = np.array([len(g.split()) for g in G]); bl = np.array([len(C[n][best[n]].split()) for n in range(len(ids))])
keep = (bs - gr >= args.margin) & (bl >= 0.5 * gl) & (bl <= 2 * gl) & (bl >= 3)
print(f"items {len(ids)} | greedy F1 vs gold {gr.mean():.4f} | mean sample F1 {sc[:,1:].mean():.4f} | best-of-8 {sc[:,1:].max(1).mean():.4f} | kept {keep.sum()} ({keep.mean():.2f})")
print(f"words: gold {gl.mean():.1f} greedy {np.mean([len(c[0].split()) for c in C]):.1f} kept-best {bl[keep].mean():.1f}")
Path(args.out).parent.mkdir(exist_ok=True)
with open(args.out, "w") as f:
    for n in np.where(keep)[0]:
        r = train[ids[n]]
        f.write(json.dumps({"id": r["id"] + "_raft", "track": "en", "image": r["image"], "question": r["question"], "answer": C[n][best[n]]}, ensure_ascii=False) + "\n")
print("wrote", args.out)
