"""T02: retrieval-augmented few-shot (kNN over the train split), base Qwen3.5-4B.

Systems (k = 3 reference examples in the prompt, text only, from OTHER images):
  rand3     random train examples of the same track           -> isolates "seeing the reference style/length"
  txt3      nearest train questions (e5, same track)           -> style + topical knowledge
  img3      nearest train images (SigLIP-2)                    -> same landmark/dish/object
  mix3      0.5 * image sim + 0.5 * question sim
  mix3_en   (Arabic tracks only) mix3 neighbours shown in English, answer still in the target variety (M4-RAG: English
            context tends to beat non-English context)
Control for style/length only = len20 (T01). Control for the base model = qwen_z1.
"""

import json
import random

import numpy as np

from .. import common as C
from . import templates as P
from .index import TrainIndex, embed_images, embed_texts
from mmcqa_exp import data, settings as S

K = 3


def main(argv=None):
    args = C.parse("t02", argv, default_budget=5.0)
    ctx = C.start("t02", args)
    train = data.train_rows()
    data.fetch_images("train", ctx.media, data.images_needed(train))
    index = TrainIndex(train, ctx.media, S.TRACKS)
    train_by_track = {t: train[t] for t in S.TRACKS}

    jobs, stats = [], {"k": K, "per_track": {}}
    train_ids = set(index.ids)
    for track, rows in ctx.eval_set.items():
        q_img = embed_images([str(ctx.media / r["image"]) for r in rows])
        q_txt = embed_texts([r["question"] for r in rows])
        sets = {"txt3": (0.0, 1.0), "img3": (1.0, 0.0), "mix3": (0.5, 0.5)}
        tops, scores = {}, {}
        for name, (wi, wt) in sets.items():
            tops[name], scores[name] = index.query(track, q_img, q_txt, wi, wt, K)
        rng = random.Random(S.SEED + S.TRACKS.index(track))
        overlap = sum(1 for r in rows if r["id"] in train_ids)
        stats["per_track"][track] = {
            "dev_ids_also_in_train": overlap,
            "img_top1_sim_mean": float(scores["img3"][:, 0].mean()),
            "img_top1_sim_ge_0.9": int((scores["img3"][:, 0] >= 0.9).sum()),
            "img_top1_sim_ge_0.95": int((scores["img3"][:, 0] >= 0.95).sum()),
            "txt_top1_sim_mean": float(scores["txt3"][:, 0].mean())}
        for n, r in enumerate(rows):
            q = r["question"]

            def pairs(positions, source_track):
                # most similar example last, i.e. closest to the question
                return [(train_by_track[source_track][p]["question"], train_by_track[source_track][p]["answer"])
                        for p in reversed(list(positions))]
            rand_pos = rng.sample(range(len(index.ids)), K)
            jobs.append(C.make_job("rand3", track, r, P.p_examples(q, track, pairs(rand_pos, track)),
                                   meta={"examples": [index.ids[p] for p in rand_pos]}))
            for name in ("txt3", "img3", "mix3"):
                pos = tops[name][n]
                jobs.append(C.make_job(name, track, r, P.p_examples(q, track, pairs(pos, track)),
                                       meta={"examples": [index.ids[p] for p in pos],
                                             "sims": [round(float(s), 3) for s in scores[name][n]]}))
            if track != "en":
                pos = tops["mix3"][n]
                jobs.append(C.make_job("mix3_en", track, r,
                                       P.p_examples(q, track, pairs(pos, "en"), answer_lang=S.VARIETY[track],
                                                    examples_lang_note=" (the examples are in English)"),
                                       meta={"examples": [index.ids[p] for p in pos]}))
    (ctx.work / "logs").mkdir(parents=True, exist_ok=True)
    (ctx.work / "logs" / "t02_retrieval_stats.json").write_text(json.dumps(stats, indent=2))
    print("[t02] retrieval stats", json.dumps(stats), flush=True)
    status = C.run_jobs(ctx, "t02", jobs)
    C.finish(ctx, status)
    return status


if __name__ == "__main__":
    main()
