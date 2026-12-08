"""Candidate pools from E4 for dev rows (first N per track): greedy (fp16 control), beam-4, 8 samples (one call, num_return_sequences).
Used for: per-track beam-4 check on dev500 (plan 14 lever 1), knowledge-aware selection / MBR / oracle at n=500 (plan 15 K-a).
Outputs predictions/<system>/dev_<track>.jsonl with raw 'alternatives' for the samples (merge also writes <system>_s<k>)."""
from .. import common as C
from mmcqa_exp.prompts import p_new


def main(argv=None):
    def extra(ap):
        ap.add_argument("--tracks", default="en")
        ap.add_argument("--arms", default="greedy,beam4,samp8")
        ap.add_argument("--split", default="dev", choices=["dev", "train", "devtest"])
        ap.add_argument("--start", type=int, default=0, help="first dev row (rows 500-999 = selector-training slice)")
    args = C.parse("cand", argv, default_budget=5.0, default_rows=500, extra=extra)
    ctx = C.start("cand", args)
    adapter = C.stage_adapter(ctx, "E4")
    tracks, arms = args.tracks.split(","), args.arms.split(",")
    if args.start or args.split != "dev":
        from mmcqa_exp import data
        ctx.eval_set = {t: data.load_rows(args.split, t)[args.start:args.start + args.rows] for t in tracks}
        data.fetch_images(args.split, ctx.media, data.images_needed(ctx.eval_set))
    else:
        ctx.eval_set = {t: ctx.eval_set[t] for t in tracks}
    jobs = []
    for t in tracks:
        for r in ctx.eval_set[t]:
            q = p_new(r["question"], t)
            if args.split != "dev":
                pass
            if "greedy" in arms:
                jobs.append(C.make_job("e4_greedy", t, r, q, adapter=adapter))
            if "beam4" in arms:
                jobs.append(C.make_job("e4_beam4", t, r, q, adapter=adapter, gen={"num_beams": 4}))
            if "samp16" in arms:
                jobs.append(C.make_job("e4_samp16", t, r, q, adapter=adapter, do_sample=True, temperature=0.8, top_p=0.95,
                                       seed=2, gen={"num_return_sequences": 16}))
            if "samp8" in arms:
                jobs.append(C.make_job("e4_samp8", t, r, q, adapter=adapter, do_sample=True, temperature=0.8, top_p=0.95,
                                       seed=1, gen={"num_return_sequences": 8}))
    for j in jobs:
        j["split"] = args.split
    status = C.run_jobs(ctx, "cand", jobs)
    C.finish(ctx, status)
    if args.rows <= 5:
        C.smoke_ok(status)
    return status


if __name__ == "__main__":
    main()
