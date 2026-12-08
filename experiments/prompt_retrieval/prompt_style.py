"""T01: length and prompt style, zero-shot base Qwen3.5-4B. Control = qwen_z1 (p_new) from Phase 2 (dev500)."""

import sys

from .. import common as C
from . import templates as P


def main(argv=None):
    args = C.parse("t01", argv, default_budget=4.5)
    ctx = C.start("t01", args)
    jobs = []
    for track, rows in ctx.eval_set.items():
        for r in rows:
            q = r["question"]
            jobs += [C.make_job("len12", track, r, P.p_length(q, track, 12)),
                     C.make_job("len20", track, r, P.p_length(q, track, 20)),
                     C.make_job("len30", track, r, P.p_length(q, track, 30)),
                     C.make_job("persona20", track, r, P.p_persona(q, track, 20))]
            if track != "en":
                jobs.append(C.make_job("dialect20", track, r, P.p_dialect(q, track, 20)))
    status = C.run_jobs(ctx, "t01", jobs)
    C.finish(ctx, status)
    return status


if __name__ == "__main__":
    main()
