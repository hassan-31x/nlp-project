"""R0 (oracle-hint gate): does knowledge in the prompt help the FINE-TUNED model at all, even when the hint is perfect?

English only, first N dev rows, E4 adapter, greedy, three arms on the same ids in one session:
  r0_control  p_new as trained (no hint)
  r0_oracle   p_new + one line "Known fact: the image shows <entity from the GOLD answer>."   (ceiling)
  r0_wrong    same line but the entity belongs to a different item                             (cost of a bad hint)
Decision rule (set before the run, see research/13_knowledge_base_plan.md section 8):
  oracle - control < +0.010 (or CI includes 0)  -> knowledge-in-prompt without training is dead; keep only R1/R4.
  oracle - control >= +0.010 and wrong - control > -0.010 -> hints are worth building (R2/R3).
"""
from .. import common as C
from mmcqa_exp.prompts import p_new

TRACK = "en"


def hint_prompt(question: str, entity: str) -> str:
    base = p_new(question, TRACK)
    q = question.strip()
    assert base.startswith(q)
    return f"{q}\nKnown fact: the image shows {entity}.\n{base[len(q):].lstrip()}"


def main(argv=None):
    args = C.parse("r0", argv, default_budget=1.5, default_rows=150)
    ctx = C.start("r0", args)
    ctx.eval_set = {TRACK: ctx.eval_set[TRACK]}
    adapter = C.stage_adapter(ctx, "E4")
    hints = {h["id"]: h["entity"] for h in C.load_inputs_file("r0_hints_en150.jsonl")}
    rows = [r for r in ctx.eval_set[TRACK] if hints.get(r["id"])]
    ctx.eval_set = {TRACK: rows}
    shift = max(1, len(rows) // 3)                      # a fixed, different item's entity for the wrong-hint arm
    jobs = []
    for i, r in enumerate(rows):
        q = r["question"]
        wrong = hints[rows[(i + shift) % len(rows)]["id"]]
        jobs.append(C.make_job("r0_control", TRACK, r, p_new(q, TRACK), adapter=adapter))
        jobs.append(C.make_job("r0_oracle", TRACK, r, hint_prompt(q, hints[r["id"]]), adapter=adapter,
                               meta={"entity": hints[r["id"]]}))
        jobs.append(C.make_job("r0_wrong", TRACK, r, hint_prompt(q, wrong), adapter=adapter, meta={"entity": wrong}))
    status = C.run_jobs(ctx, "r0", jobs)
    C.finish(ctx, status)
    if args.rows <= 5:
        C.smoke_ok(status)
    return status


if __name__ == "__main__":
    main()
