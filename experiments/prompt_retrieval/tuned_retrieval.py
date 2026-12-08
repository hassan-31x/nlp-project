"""T11 (experiment E2): retrieval few-shot on the FINE-TUNED model (S2 LoRA adapter, never trained with examples in
the prompt). Question: does the +0.027 that three retrieved examples gave the base model survive fine-tuning?
  s2_rand3  3 random train examples   -> style-only control (the fine-tuned model already knows the style)
  s2_mix3   3 nearest train examples (0.5 image + 0.5 question similarity)
Control: S2's own answers (sft_S2, prompt p_new) on the same ids, scored from the Phase 1 dev500 predictions."""

import json
import random

from .. import common as C
from . import templates as P
from .index import TrainIndex, embed_images, embed_texts
from mmcqa_exp import data, settings as S

K = 3


def main(argv=None):
    args = C.parse("t11", argv, default_budget=4.5)
    ctx = C.start("t11", args)
    adapter = C.stage_adapter(ctx, "S2")
    train = data.train_rows()
    data.fetch_images("train", ctx.media, data.images_needed(train))
    index = TrainIndex(train, ctx.media, S.TRACKS)
    jobs = []
    for track, rows in ctx.eval_set.items():
        q_img = embed_images([str(ctx.media / r["image"]) for r in rows])
        q_txt = embed_texts([r["question"] for r in rows])
        top, sims = index.query(track, q_img, q_txt, 0.5, 0.5, K)
        rng = random.Random(S.SEED + S.TRACKS.index(track))
        for n, r in enumerate(rows):
            def pairs(pos):
                return [(train[track][p]["question"], train[track][p]["answer"]) for p in reversed(list(pos))]
            rp = rng.sample(range(len(index.ids)), K)
            jobs.append(C.make_job("s2_rand3", track, r, P.p_examples(r["question"], track, pairs(rp)), adapter=adapter,
                                   meta={"examples": [index.ids[p] for p in rp]}))
            jobs.append(C.make_job("s2_mix3", track, r, P.p_examples(r["question"], track, pairs(top[n])), adapter=adapter,
                                   meta={"examples": [index.ids[p] for p in top[n]],
                                         "sims": [round(float(s), 3) for s in sims[n]]}))
    status = C.run_jobs(ctx, "t11", jobs)
    C.finish(ctx, status)
    return status


if __name__ == "__main__":
    main()
