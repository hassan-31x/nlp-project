"""E4-recipe bf16 LoRA for a Qwen2.5-VL-type model (Fanar-2-Oryx-IVU) on one 48 GB GPU. Resumable.
Same recipe as E4 / the Pangea run: p_new prompt, answer-only loss (E4's SFTCollator), LoRA r64 alpha 32 dropout .05 on every
linear layer of the language model, AdamW lr 2e-4 cosine 3% warmup wd 0 clip 1.0, effective batch 16, 1 epoch over ALL train
rows of the tracks, seed 2027, 448x448 pixel cap (same as E4), greedy 96 new tokens. Answers for dev rows 0..eval_rows-1."""
import argparse, csv, json, os, random, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", type=Path, required=True)
ap.add_argument("--repo", default="QCRI/Fanar-2-Oryx-IVU")
ap.add_argument("--system", default="fanar_e4cfg")
ap.add_argument("--media", type=Path, default=Path("/workspace/media"))
ap.add_argument("--tracks", default="en,msa,arz")
ap.add_argument("--rows-per-track", type=int, default=0)
ap.add_argument("--micro-batch", type=int, default=4)
ap.add_argument("--effective-batch", type=int, default=16)
ap.add_argument("--eval-rows", type=int, default=500)
ap.add_argument("--gen-batch", type=int, default=1)
ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--save-every", type=int, default=250)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--lora-r", type=int, default=64)
ap.add_argument("--lora-alpha", type=int, default=32)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
LORA_R, LORA_ALPHA, LORA_DROP, LR, WARM, WD, CLIP, SEED = args.lora_r, args.lora_alpha, 0.05, args.lr, 0.03, 0.0, 1.0, 2027
USD_PER_HOUR = float(os.environ.get("USD_PER_HOUR", "0.5")); BUDGET_USD = float(os.environ.get("BUDGET_USD", "5.0"))
if args.smoke:
    args.rows_per_track, args.max_steps, args.eval_rows, args.effective_batch, args.save_every = 16, 4, 4, 8, 2

import numpy as np, torch
from PIL import Image
from mmcqa_exp import data
from mmcqa_exp.prompts import p_new
from mmcqa_exp.sft.collate import SFTCollator, prompt_text_for
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

T0 = time.time(); run = args.run_dir; (run / "logs").mkdir(parents=True, exist_ok=True)
tracks = args.tracks.split(",")
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
log = lambda *a: print(f"[{(time.time()-T0)/60:6.1f}m]", *a, flush=True)

examples = []
for t in tracks:
    rows = data.load_rows("train", t)
    rows = rows[:args.rows_per_track] if args.rows_per_track else rows
    for r in rows:
        a = str(r.get("answer") or "").strip()
        if a:
            examples.append({"id": r["id"], "track": t, "image": str(args.media / r["image"]),
                             "prompt": p_new(r["question"], t), "answer": a[:1500]})
random.Random(SEED).shuffle(examples)
dev = {t: data.load_rows("dev", t)[:args.eval_rows] for t in tracks}
assert all(os.path.isfile(e["image"]) for e in examples), "train images missing"
accum = args.effective_batch // args.micro_batch
max_steps = args.max_steps or len(examples) // args.effective_batch
log(f"{len(examples)} examples {({t: sum(e['track']==t for e in examples) for t in tracks})}; {max_steps} steps, micro {args.micro_batch} x accum {accum}")

proc = AutoProcessor.from_pretrained(args.repo, min_pixels=256 * 256, max_pixels=448 * 448)
model = AutoModelForImageTextToText.from_pretrained(args.repo, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
log("model class", type(model).__name__)
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
import torch.nn as nn
targets = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and not any(s in n.lower() for s in ("visual", "lm_head", "embed", "merger", "vision"))
           and min(m.in_features, m.out_features) >= 64]
assert len(targets) >= 8, targets[:5]
pm = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROP, bias="none", target_modules=targets))
for p in pm.parameters():
    if p.requires_grad: p.data = p.data.float()
pm.print_trainable_parameters(); log(f"{len(targets)} LoRA target modules, e.g. {targets[0]}")
params = [p for p in pm.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD, betas=(0.9, 0.999))
sched = get_cosine_schedule_with_warmup(opt, max(1, int(WARM * max_steps)), max_steps)
collate = SFTCollator(proc)

state = run / "state"; step = 0
if (state / "optim.pt").exists():
    from safetensors.torch import load_file
    set_peft_model_state_dict(pm, load_file(str(state / "adapter" / "adapter_model.safetensors")))
    blob = torch.load(state / "optim.pt", map_location="cpu", weights_only=False)
    opt.load_state_dict(blob["optimizer"]); sched.load_state_dict(blob["scheduler"]); step = blob["step"]
    for p in params: p.data = p.data.float()
    log(f"resumed from step {step}")


def save_state(step):
    import shutil
    tmp = run / "state_tmp"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
    pm.save_pretrained(str(tmp / "adapter"))
    torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "step": step}, tmp / "optim.pt")
    shutil.rmtree(state, ignore_errors=True); tmp.rename(state)


if step < max_steps:
    todo = examples[step * args.effective_batch: max_steps * args.effective_batch]
    dl = torch.utils.data.DataLoader(todo, batch_size=args.micro_batch, shuffle=False, num_workers=args.workers,
                                     collate_fn=collate, prefetch_factor=4)
    pm.train(); opt.zero_grad(set_to_none=True)
    csvf = open(run / "logs" / "train.csv", "a"); w = csv.writer(csvf)
    if step == 0: w.writerow(["step", "loss", "lr", "grad_norm", "elapsed_min", "mem_gb"])
    t_start = time.time(); s0 = step; micro = 0; run_loss = 0.0
    for b in dl:
        b = {k: v.cuda() for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = pm(**b)
        (out.loss / accum).backward(); run_loss += out.loss.item() / accum; micro += 1
        if micro == accum:
            gn = float(torch.nn.utils.clip_grad_norm_(params, CLIP))
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1; micro = 0
            w.writerow([step, round(run_loss, 4), sched.get_last_lr()[0], round(gn, 3), round((time.time() - T0) / 60, 2),
                        round(torch.cuda.max_memory_allocated() / 2**30, 1)]); csvf.flush()
            if step % 10 == 0 or step <= 3:
                log(f"step {step}/{max_steps} loss {run_loss:.3f} gn {gn:.2f} lr {sched.get_last_lr()[0]:.2e} mem {torch.cuda.max_memory_allocated()/2**30:.1f}G")
            run_loss = 0.0
            if step - s0 == 10 and not args.smoke:
                sec = (time.time() - t_start) / 10; hrs = (max_steps - step) * sec / 3600; cost = hrs * USD_PER_HOUR
                log(f"SPEED {sec:.1f}s/step -> remaining {hrs:.1f} h = ${cost:.2f} at ${USD_PER_HOUR}/h (budget ${BUDGET_USD})")
                if cost > BUDGET_USD:
                    log("STOP: projected cost exceeds the budget."); sys.exit(3)
            if step % args.save_every == 0 and step < max_steps:
                save_state(step); log(f"state saved at step {step}")
    save_state(step)
pm.save_pretrained(str(run / "adapter_final")); log("final adapter saved")

# ---- batched greedy answers (left padding), resumable
pm.eval(); model.config.use_cache = True; proc.tokenizer.padding_side = "left"
for t in tracks:
    outp = run / "predictions" / args.system / f"dev_{t}.jsonl"; outp.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(outp)} if outp.exists() else set()
    todo = [r for r in dev[t] if r["id"] not in done]
    with open(outp, "a") as f:
        for i in range(0, len(todo), args.gen_batch):
            chunk = todo[i:i + args.gen_batch]
            imgs = [Image.open(args.media / r["image"]).convert("RGB") for r in chunk]
            texts = [prompt_text_for(proc, p_new(r["question"], t)) for r in chunk]
            enc = proc(text=texts, images=imgs, padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                gen = pm.generate(**enc, max_new_tokens=96, do_sample=False)
            new = gen[:, enc["input_ids"].shape[1]:]
            for r, ids in zip(chunk, new):
                f.write(json.dumps({"id": r["id"], "track": t, "answer": proc.tokenizer.decode(ids, skip_special_tokens=True).strip(),
                                    "new_tokens": int((ids != proc.tokenizer.pad_token_id).sum())}, ensure_ascii=False) + "\n")
            f.flush()
            if (i // args.gen_batch) % 5 == 0:
                log(f"answers {t} {i}/{len(todo)} :: {proc.tokenizer.decode(new[0], skip_special_tokens=True)[:80]!r}")
(run / "done.json").write_text(json.dumps({"steps": step, "minutes": (time.time() - T0) / 60}))
log("done")
