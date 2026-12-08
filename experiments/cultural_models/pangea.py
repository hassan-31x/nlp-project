"""CulturalPangea-7B bf16 LoRA with the E4 recipe, on one rented 48 GB GPU. Resumable. Run with python -m experiments.cultural_models.pangea.

E4 settings kept: p_new prompt, answer-only loss, LoRA r64 alpha 32 dropout 0.05 on every linear layer of the language
model (vision tower and projector frozen), AdamW lr 2e-4 cosine with 3% warmup, wd 0, clip 1.0, effective batch 16,
1 epoch over ALL train rows of the tracks (10k per track, same ids in en and msa as in E4), seed 2027, bf16 base +
fp32 LoRA weights under bf16 autocast, greedy decoding, 96 new tokens.
Differences forced by the model: images are ONE 384x384 tile (SigLIP, 729 visual tokens, 'pad'), not Qwen's 448x448 cap;
LLaVA-NeXT chat template; transformers 4.37 stack.
Cost guard: after 10 optimizer steps the projected cost is printed; the run stops if it exceeds BUDGET_USD.
After training: greedy answers for dev rows 0..eval_rows-1 of each track (written incrementally, resumable). Scoring is
done locally on the Mac, not here.
"""
import argparse, csv, json, math, os, random, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", type=Path, required=True)
ap.add_argument("--media", type=Path, default=Path("/workspace/media"))
ap.add_argument("--tracks", default="en,msa")
ap.add_argument("--rows-per-track", type=int, default=0, help="0 = all train rows")
ap.add_argument("--micro-batch", type=int, default=4)
ap.add_argument("--effective-batch", type=int, default=16)
ap.add_argument("--eval-rows", type=int, default=500)
ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--save-every", type=int, default=250)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--lora-r", type=int, default=64)
ap.add_argument("--lora-alpha", type=int, default=32)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()

LORA_R, LORA_ALPHA, LORA_DROP, LR, WARM, WD, CLIP, SEED = args.lora_r, args.lora_alpha, 0.05, args.lr, 0.03, 0.0, 1.0, 2027
USD_PER_HOUR = float(os.environ.get("USD_PER_HOUR", "0.5")); BUDGET_USD = float(os.environ.get("BUDGET_USD", "5.0"))
if args.smoke:
    args.rows_per_track, args.max_steps, args.eval_rows, args.effective_batch, args.save_every = 24, 6, 4, 8, 3

import numpy as np
import torch
from PIL import Image
from mmcqa_exp import data
from mmcqa_exp.prompts import p_new
from mmcqa_exp.backends.pangea import PangeaBackend

T0 = time.time()
run = args.run_dir; (run / "logs").mkdir(parents=True, exist_ok=True)
tracks = args.tracks.split(",")
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


def log(*a):
    print(f"[{(time.time()-T0)/60:6.1f}m]", *a, flush=True)


# ------------------------------------------------------------------------------------------------ data
examples = []
for t in tracks:
    rows = data.load_rows("train", t)
    if args.rows_per_track:
        rows = rows[:args.rows_per_track]
    for r in rows:
        a = str(r.get("answer") or "").strip()
        if a:
            examples.append({"id": r["id"], "track": t, "image": str(args.media / r["image"]),
                             "prompt": p_new(r["question"], t), "answer": a[:1500]})
random.Random(SEED).shuffle(examples)
dev = {t: data.load_rows("dev", t)[:args.eval_rows] for t in tracks}
missing = [e["image"] for e in examples if not os.path.isfile(e["image"])]
assert not missing, f"{len(missing)} train images missing, e.g. {missing[:2]} (run setup.sh)"
accum = args.effective_batch // args.micro_batch
assert accum * args.micro_batch == args.effective_batch
steps_per_epoch = len(examples) // args.effective_batch
max_steps = args.max_steps or steps_per_epoch
log(f"{len(examples)} train examples {({t: sum(e['track']==t for e in examples) for t in tracks})}; "
    f"{max_steps} optimizer steps, micro-batch {args.micro_batch} x accum {accum}")

# ------------------------------------------------------------------------------------------------ model
be = PangeaBackend(four_bit=False).load()            # bf16 on Ampere/Ada, no quantisation
tok, base, proc = be.tokenizer, be.model, be.image_processor
base.config.image_aspect_ratio = "pad"
from llava.constants import IMAGE_TOKEN_INDEX
from llava.mm_utils import process_images, tokenizer_image_token
from peft import LoraConfig, get_peft_model

base.config.use_cache = False
base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
base.enable_input_require_grads()
pm = get_peft_model(base, LoraConfig(
    r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROP, bias="none",
    target_modules=r".*model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"))
for p in pm.parameters():
    if p.requires_grad:
        p.data = p.data.float()
pm.print_trainable_parameters()
lm = pm.base_model.model
be.model = lm
params = [p for p in pm.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD, betas=(0.9, 0.999))
from transformers import get_cosine_schedule_with_warmup
sched = get_cosine_schedule_with_warmup(opt, max(1, int(WARM * max_steps)), max_steps)

SYS = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<image>\n"
PAD = tok.pad_token_id if tok.pad_token_id is not None else 0


class Cfg:  # only what process_images reads for the 'pad' path
    image_aspect_ratio = "pad"


def collate(batch):
    ids, labs, pix = [], [], []
    for ex in batch:
        img = Image.open(ex["image"]).convert("RGB")
        pix.append(process_images([img], proc, Cfg())[0])
        pre = tokenizer_image_token(SYS + ex["prompt"] + "<|im_end|>\n<|im_start|>assistant\n", tok, IMAGE_TOKEN_INDEX)
        ans = tok(ex["answer"] + "<|im_end|>", add_special_tokens=False).input_ids[:200]
        ids.append(pre + ans); labs.append([-100] * len(pre) + ans)
    L = max(map(len, ids))
    return {"input_ids": torch.tensor([x + [PAD] * (L - len(x)) for x in ids]),
            "labels": torch.tensor([x + [-100] * (L - len(x)) for x in labs]),
            "attention_mask": torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids]),
            "images": torch.stack(pix), "sizes": [(384, 384)] * len(batch)}


# ------------------------------------------------------------------------------------------------ resume
state = run / "state"; step = 0
if (state / "optim.pt").exists():
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(pm, load_file(str(state / "adapter" / "adapter_model.safetensors")))
    blob = torch.load(state / "optim.pt", map_location="cpu", weights_only=False)
    opt.load_state_dict(blob["optimizer"]); sched.load_state_dict(blob["scheduler"]); step = blob["step"]
    for p in params: p.data = p.data.float()
    log(f"resumed from step {step}")


def save_state(step):
    tmp = run / "state_tmp"; tmp.mkdir(exist_ok=True)
    pm.save_pretrained(str(tmp / "adapter"))
    torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "step": step}, tmp / "optim.pt")
    if state.exists():
        import shutil; shutil.rmtree(state)
    tmp.rename(state)


# ------------------------------------------------------------------------------------------------ train
if step < max_steps:
    todo = examples[step * args.effective_batch: max_steps * args.effective_batch]
    dl = torch.utils.data.DataLoader(todo, batch_size=args.micro_batch, shuffle=False, num_workers=args.workers,
                                     collate_fn=collate, prefetch_factor=4, persistent_workers=False)
    lm.train(); opt.zero_grad(set_to_none=True)
    csvf = open(run / "logs" / "train.csv", "a"); w = csv.writer(csvf)
    if step == 0: w.writerow(["step", "loss", "lr", "grad_norm", "elapsed_min", "mem_gb"])
    t_start = time.time(); s0 = step; micro = 0; run_loss = 0.0
    for b in dl:
        pix = b["images"].to("cuda", dtype=torch.bfloat16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = lm(input_ids=b["input_ids"].cuda(), attention_mask=b["attention_mask"].cuda(), labels=b["labels"].cuda(),
                     images=pix, image_sizes=b["sizes"], use_cache=False)
        (out.loss / accum).backward(); run_loss += out.loss.item() / accum; micro += 1
        if micro == accum:
            gn = float(torch.nn.utils.clip_grad_norm_(params, CLIP))
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1; micro = 0
            w.writerow([step, round(run_loss, 4), sched.get_last_lr()[0], round(gn, 3), round((time.time() - T0) / 60, 2),
                        round(torch.cuda.max_memory_allocated() / 2**30, 1)]); csvf.flush()
            if step % 10 == 0 or step <= 3:
                log(f"step {step}/{max_steps} loss {run_loss:.3f} gn {gn:.2f} lr {sched.get_last_lr()[0]:.2e} "
                    f"mem {torch.cuda.max_memory_allocated()/2**30:.1f}G")
            run_loss = 0.0
            if step - s0 == 10 and not args.smoke:
                sec = (time.time() - t_start) / 10; hrs = (max_steps - step) * sec / 3600
                cost = hrs * USD_PER_HOUR
                log(f"SPEED {sec:.1f}s/step -> remaining {hrs:.1f} h = ${cost:.2f} for training at ${USD_PER_HOUR}/h (budget ${BUDGET_USD})")
                (run / "logs" / "speed.json").write_text(json.dumps({"sec_per_step": sec, "projected_hours": hrs, "projected_usd": cost}))
                if cost > BUDGET_USD:
                    log("STOP: projected cost exceeds the budget. Lower --rows-per-track or raise BUDGET_USD."); sys.exit(3)
            if step % args.save_every == 0 and step < max_steps:
                save_state(step); log(f"state saved at step {step}")
    save_state(step)
pm.save_pretrained(str(run / "adapter_final")); log("final adapter saved")

# ------------------------------------------------------------------------------------------------ answers
lm.eval(); lm.config.use_cache = True
for t in tracks:
    outp = run / "predictions" / "pangea_e4cfg" / f"dev_{t}.jsonl"; outp.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(outp)} if outp.exists() else set()
    with open(outp, "a") as f:
        for i, r in enumerate(dev[t]):
            if r["id"] in done:
                continue
            img = Image.open(args.media / r["image"]).convert("RGB")
            res = be.answer(img, p_new(r["question"], t), 96)
            f.write(json.dumps({"id": r["id"], "track": t, "answer": res["raw_answer"], "new_tokens": res["new_tokens"]},
                               ensure_ascii=False) + "\n"); f.flush()
            if i % 50 == 0:
                log(f"answers {t} {i}/{len(dev[t])} :: {res['raw_answer'][:80]!r}")
(run / "done.json").write_text(json.dumps({"steps": step, "minutes": (time.time() - T0) / 60}))
log("done")
