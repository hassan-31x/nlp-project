"""bf16 LoRA fine-tune of Qwen3.5-4B on one rented GPU, with exact resume.

    python -m mmcqa_exp.rp.train --run-dir /workspace/runs/E4_r64_1ep --data-dir /workspace/data \
        --media /workspace/data/media [--smoke] [--set lora_r=32 --set lr=1e-4 ...]

Re-running the same command after a crash, a SIGTERM or a pod restart continues from the last resume
point (every ``save_state_every`` steps) with the same data order, optimizer, scheduler and RNG state.

Run folder:
    config.json                      the RunConfig, its train hash, environment, kernels in use
    metrics/train.csv                step, loss, lr, grad norm, tokens/s, s/step, elapsed, ETA, cost
    metrics/eval_loss.csv            step, eval loss overall and per track (dev rows 900-949)
    metrics/devmini.csv              written by the scorer watcher: official F1 per checkpoint (dev rows 500-599)
    checkpoints/step_NNNNN/          LoRA adapter at every dev-mini point (the last one = end of training)
    evals/devmini/step_NNNNN/        greedy answers of that checkpoint (dev_<track>.jsonl + COMPLETE)
    state/                           resume point (adapter + optimizer/scheduler/RNG + data position)
    train_done.json | train_failed.json | train_aborted.json
"""

import argparse
import csv
import json
import math
import os
import random
import shutil
import signal
import sys
import time
from pathlib import Path

from .. import settings as S
from ..util import dump_json, environment, read_jsonl, write_jsonl
from .config import SMOKE, RunConfig, with_overrides
from .generate import generate_answers, left_padding_processor, make_items

MAX_OOM_SKIPS = 5
MAX_NONFINITE = 8
STEP_OVERHEAD = 1.06          # eval-loss, dev-mini and saving on top of the pure step time
PROBE_STEPS = 3


# ----------------------------------------------------------------------------- data order (exactly resumable)
class MicroBatches:
    """Yields lists of example indices. Micro-batch ``k`` is the same whatever step training resumes from:
    epoch ``e`` uses a fixed permutation (seed + e), so a resume only needs ``k``."""

    def __init__(self, n_examples, micro_batch, seed, start, stop):
        self.n, self.bs, self.seed, self.start, self.stop = n_examples, micro_batch, seed, start, stop
        self.per_epoch = n_examples // micro_batch
        if self.per_epoch < 1:
            raise ValueError("fewer examples than one micro-batch")
        self._perm = {}

    def perm(self, epoch):
        if epoch not in self._perm:
            order = list(range(self.n))
            random.Random(self.seed + epoch).shuffle(order)
            self._perm = {epoch: order}
        return self._perm[epoch]

    def __iter__(self):
        for k in range(self.start, self.stop):
            e, i = divmod(k, self.per_epoch)
            yield self.perm(e)[i * self.bs:(i + 1) * self.bs]

    def __len__(self):
        return self.stop - self.start


class ListDataset:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_loader(examples, collator, sampler, num_workers):
    """Own generator: creating an iterator must not draw from the global RNG (that would shift dropout after
    a resume and break exact reproducibility)."""
    import torch
    from torch.utils.data import DataLoader
    kw = {"num_workers": num_workers, "pin_memory": num_workers > 0, "generator": torch.Generator().manual_seed(0)}
    if num_workers > 0:
        kw["prefetch_factor"] = 4
    return DataLoader(ListDataset(examples), batch_sampler=sampler, collate_fn=collator, **kw)


# ----------------------------------------------------------------------------- model helpers
def lora_targets(model, min_dim=64) -> list:
    """Every Linear layer of the language model (same rule as S2): no vision tower, head, embeddings, MTP."""
    import torch.nn as nn
    names = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        low = name.lower()
        if any(s in low for s in ("visual", "lm_head", "embed", "mtp")):
            continue
        if min(module.in_features, module.out_features) < min_dim:
            continue
        names.append(name)
    return names


def add_lora(model, cfg: RunConfig, log_path=None):
    import torch
    from peft import LoraConfig, get_peft_model
    model.config.use_cache = False
    targets = lora_targets(model)
    if len(targets) < 8:
        raise RuntimeError(f"Only {len(targets)} LoRA target modules found: {targets[:5]}")
    lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, bias="none",
                      task_type="CAUSAL_LM", target_modules=targets)
    model = get_peft_model(model, lora)
    for p in model.parameters():                      # trainable LoRA weights in fp32 (bf16 compute via autocast)
        if p.requires_grad:
            p.data = p.data.float()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    if log_path:
        Path(log_path).write_text(f"trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)\n"
                                  f"{len(targets)} target modules:\n" + "\n".join(targets) + "\n")
    print(f"[train] LoRA r{cfg.lora_r} alpha{cfg.lora_alpha} on {len(targets)} modules, "
          f"{trainable / 1e6:.1f}M trainable parameters", flush=True)
    return model


def set_checkpointing(model, on: bool) -> None:
    if on:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    else:
        model.gradient_checkpointing_disable()


def lm_loss(logits, labels):
    import torch.nn.functional as F
    shift_logits, shift_labels = logits[:, :-1, :], labels[:, 1:]
    mask = shift_labels != -100
    return F.cross_entropy(shift_logits[mask].float(), shift_labels[mask], reduction="sum"), int(mask.sum())


def autocast(device, dtype):
    import contextlib
    import torch
    if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
        return torch.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


def forward_loss(model, batch, device, dtype):
    labels = batch["labels"].to(device, non_blocking=True)
    inputs = {k: (v.to(device, dtype=dtype, non_blocking=True) if v.is_floating_point() else v.to(device, non_blocking=True))
              for k, v in batch.items() if k != "labels"}
    with autocast(device, dtype):
        out = model(**inputs, use_cache=False)
        return lm_loss(out.logits, labels)


def adapter_state(model) -> dict:
    from peft import get_peft_model_state_dict
    return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}


def load_adapter_state(model, path) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    weights = load_file(str(Path(path) / "adapter_model.safetensors"))
    result = set_peft_model_state_dict(model, weights)
    unexpected = getattr(result, "unexpected_keys", None) or []
    missing = [k for k in (getattr(result, "missing_keys", None) or []) if "lora_" in k]
    if unexpected or missing:
        raise RuntimeError(f"Resume adapter does not match the model: missing {missing[:3]}, unexpected {unexpected[:3]}")


def atomic_dir(final: Path):
    """Write into ``final.tmp`` and rename at the end, so a crash never leaves a half-written folder."""
    tmp = final.with_name(final.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    return tmp


def commit_dir(tmp: Path, final: Path) -> None:
    old = final.with_name(final.name + ".old")
    if final.exists():
        if old.exists():
            shutil.rmtree(old)
        final.rename(old)
    tmp.rename(final)
    if old.exists():
        shutil.rmtree(old)


# ----------------------------------------------------------------------------- trainer
class CsvLog:
    def __init__(self, path, fields):
        self.path, self.fields = Path(path), fields
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        self.fh = self.path.open("a", newline="")
        self.w = csv.DictWriter(self.fh, fieldnames=fields)
        if new:
            self.w.writeheader()

    def row(self, **kw):
        self.w.writerow({k: kw.get(k) for k in self.fields})
        self.fh.flush()

    def close(self):
        self.fh.close()

    def truncate_after(self, step):
        """Drop rows logged after the resume point (they will be logged again)."""
        self.fh.close()
        rows = list(csv.DictReader(self.path.open())) if self.path.exists() else []
        keep = [r for r in rows if int(r["step"]) <= step]
        with self.path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=self.fields)
            w.writeheader()
            w.writerows(keep)
        self.fh = self.path.open("a", newline="")
        self.w = csv.DictWriter(self.fh, fieldnames=self.fields)


class Trainer:
    TRAIN_FIELDS = ["step", "epoch", "loss", "lr", "grad_norm", "tokens_per_s", "samples_per_s", "sec_per_step",
                    "elapsed_h", "eta_h", "cost_usd", "peak_mem_gb", "skipped"]

    def __init__(self, cfg: RunConfig, run_dir, model, processor, dtype, device, train_ex, eval_ex, devmini_items,
                 price_per_hour=0.0, time_limit_h=0.0):
        self.cfg, self.run = cfg, Path(run_dir)
        self.model, self.processor, self.dtype, self.device = model, processor, dtype, device
        self.train_ex, self.eval_ex, self.devmini_items = train_ex, eval_ex, devmini_items
        self.price, self.time_limit_h = price_per_hour, time_limit_h
        self.stop_signal = None
        for d in ("metrics", "checkpoints", "evals/devmini", "logs"):
            (self.run / d).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ sizing
    def probe(self, collator):
        """Largest micro-batch that fits (without gradient checkpointing first: faster), and its speed."""
        import torch
        cfg, cuda = self.cfg, self.device.type == "cuda"
        sizes = [cfg.micro_batch] if cfg.micro_batch else [b for b in (16, 8, 4, 2, 1) if cfg.effective_batch % b == 0]
        options = [(b, False) for b in sizes[:2]] + [(b, True) for b in sizes]
        total = torch.cuda.get_device_properties(self.device).total_memory / 2 ** 30 if cuda else None
        for bs, gc in options:
            accum = cfg.effective_batch // bs
            set_checkpointing(self.model, gc)
            self.model.train()
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            sampler = MicroBatches(len(self.train_ex), bs, cfg.seed + 999, 0, PROBE_STEPS * accum)
            try:
                times = []
                it = iter(make_loader(self.train_ex, collator, sampler, min(2, cfg.num_workers)))
                for _ in range(PROBE_STEPS):
                    t0 = time.time()
                    for _ in range(accum):
                        loss_sum, n = forward_loss(self.model, next(it), self.device, self.dtype)
                        (loss_sum / max(n, 1) / accum).backward()
                    if cuda:
                        torch.cuda.synchronize()
                    times.append(time.time() - t0)
                    self.model.zero_grad(set_to_none=True)
                peak = torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0.0
                if cuda and peak > 0.88 * total:
                    print(f"[train] micro-batch {bs} (checkpointing {gc}): peak {peak:.1f} of {total:.0f} GB, too close",
                          flush=True)
                    continue
                sec = sum(times[1:]) / (len(times) - 1)
                print(f"[train] probe: micro-batch {bs} x accum {accum}, checkpointing {gc}: {sec:.2f} s/step, "
                      f"peak {peak:.1f} GB", flush=True)
                return {"micro_batch": bs, "accum": accum, "checkpointing": gc, "sec_per_step": sec,
                        "probe_peak_gb": round(peak, 2), "probe_times": [round(t, 3) for t in times]}
            except torch.cuda.OutOfMemoryError:
                self.model.zero_grad(set_to_none=True)
                print(f"[train] OOM at micro-batch {bs} (checkpointing {gc})", flush=True)
            finally:
                if cuda:
                    torch.cuda.empty_cache()
        raise RuntimeError("Out of memory even at micro-batch 1 with gradient checkpointing.")

    # ------------------------------------------------------------------ evaluation
    def eval_loss(self, collator, bs) -> dict:
        import torch
        self.model.eval()
        sums, counts = {}, {}
        with torch.no_grad():
            for track in sorted({e["track"] for e in self.eval_ex}):
                ex = [e for e in self.eval_ex if e["track"] == track]
                for start in range(0, len(ex), bs):
                    loss_sum, n = forward_loss(self.model, collator(ex[start:start + bs]), self.device, self.dtype)
                    sums[track] = sums.get(track, 0.0) + float(loss_sum)
                    counts[track] = counts.get(track, 0) + n
        self.model.train()
        out = {t: sums[t] / max(counts[t], 1) for t in sums}
        out["all"] = sum(sums.values()) / max(sum(counts.values()), 1)
        return out

    def devmini(self, step) -> None:
        """Save the adapter as a checkpoint and write its greedy dev-mini answers for the scorer watcher."""
        ck = self.run / "checkpoints" / f"step_{step:05d}"
        tmp = atomic_dir(ck)
        self.model.save_pretrained(str(tmp))
        commit_dir(tmp, ck)
        out = self.run / "evals" / "devmini" / f"step_{step:05d}"
        if out.exists():                                  # answers of an earlier attempt at this step (after a resume)
            shutil.rmtree(out)
        t0 = time.time()
        answers = generate_answers(self.model, self.gen_processor, self.devmini_items, self.cfg.max_new_tokens,
                                   self.cfg.gen_batch, self.dtype)
        out.mkdir(parents=True, exist_ok=True)
        for track in sorted({it["track"] for it in self.devmini_items}):
            write_jsonl(out / f"dev_{track}.jsonl", (a for a in answers if a["track"] == track))
        words = sum(len(a["answer"].split()) for a in answers) / max(len(answers), 1)
        dump_json(out / "COMPLETE", {"step": step, "items": len(answers), "seconds": round(time.time() - t0, 1),
                                     "mean_words": round(words, 1), "adapter": str(ck)})
        print(f"[train] step {step}: dev-mini answers written ({len(answers)} items, {words:.1f} words, "
              f"{time.time() - t0:.0f}s); checkpoint {ck.name}", flush=True)

    # ------------------------------------------------------------------ resume state
    def save_state(self, step, optimizer, scheduler, sizing, elapsed_s) -> None:
        import torch
        state = self.run / "state"
        tmp = atomic_dir(state)
        self.model.save_pretrained(str(tmp / "adapter"))
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "python_rng": random.getstate(),
                    "scaler": self.scaler.state_dict() if getattr(self, "scaler", None) else None}, tmp / "optim.pt")
        dump_json(tmp / "meta.json", {"step": step, "train_hash": self.cfg.train_hash(), "sizing": sizing,
                                      "elapsed_s": elapsed_s})
        commit_dir(tmp, state)

    def load_state(self, optimizer, scheduler):
        import torch
        state = self.run / "state"
        meta = json.loads((state / "meta.json").read_text())
        if meta["train_hash"] != self.cfg.train_hash():
            raise SystemExit(f"{state} was written with a different training config (hash {meta['train_hash']} vs "
                             f"{self.cfg.train_hash()}). Use a new --run-dir or delete the folder.")
        load_adapter_state(self.model, state / "adapter")
        blob = torch.load(state / "optim.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(blob["optimizer"])
        scheduler.load_state_dict(blob["scheduler"])
        torch.set_rng_state(blob["torch_rng"])
        if blob.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(blob["cuda_rng"])
        random.setstate(blob["python_rng"])
        if blob.get("scaler") and getattr(self, "scaler", None):
            self.scaler.load_state_dict(blob["scaler"])
        return meta

    # ------------------------------------------------------------------ the loop
    def train(self) -> dict:
        import torch
        from transformers import get_cosine_schedule_with_warmup
        from ..sft.collate import SFTCollator
        cfg = self.cfg
        cuda = self.device.type == "cuda"
        collator = SFTCollator(self.processor)
        self.gen_processor = left_padding_processor(self.processor)
        t_start = time.time()
        resume = (self.run / "state" / "meta.json").exists()
        sizing = json.loads((self.run / "state" / "meta.json").read_text())["sizing"] if resume else None
        if sizing is None:
            sizing = self.probe(collator)
        bs, accum = sizing["micro_batch"], sizing["accum"]
        set_checkpointing(self.model, sizing["checkpointing"])
        steps_per_epoch = len(self.train_ex) // (bs * accum)
        max_steps = cfg.max_steps or max(1, int(round(steps_per_epoch * cfg.epochs)))
        projected_h = max_steps * sizing["sec_per_step"] * STEP_OVERHEAD / 3600
        sizing.update({"examples": len(self.train_ex), "steps_per_epoch": steps_per_epoch, "max_steps": max_steps,
                       "projected_hours": round(projected_h, 2),
                       "projected_cost_usd": round(projected_h * self.price, 2) if self.price else None})
        dump_json(self.run / "logs" / "sizing.json", sizing)
        print(f"[train] {max_steps} steps ({max_steps / steps_per_epoch:.2f} epochs of {steps_per_epoch}), "
              f"projected {projected_h:.2f} h" + (f", about ${projected_h * self.price:.2f}" if self.price else ""),
              flush=True)
        if not resume and projected_h > cfg.max_train_hours:
            dump_json(self.run / "train_aborted.json", {"reason": "projected time above max_train_hours", **sizing})
            raise SystemExit(f"Projected {projected_h:.1f} h is above max_train_hours={cfg.max_train_hours}. "
                             "Most likely the fast linear-attention kernels are missing (see logs/kernels.json). "
                             "Nothing was trained; fix the environment or raise --set max_train_hours=...")

        params = [p for p in self.model.parameters() if p.requires_grad]
        fused = {"fused": True} if cuda else {}
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.999),
                                      eps=1e-8, **fused)
        scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(cfg.warmup_ratio * max_steps)), max_steps)
        self.scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 12) if (cuda and self.dtype == torch.float16) else None
        if self.scaler:
            print("[train] fp16 compute: dynamic loss scaling on", flush=True)
        step, elapsed_before = 0, 0.0
        train_log = CsvLog(self.run / "metrics" / "train.csv", self.TRAIN_FIELDS)
        tracks = sorted({e["track"] for e in self.eval_ex})
        eval_log = CsvLog(self.run / "metrics" / "eval_loss.csv", ["step", "eval_loss"] + [f"eval_{t}" for t in tracks])
        if resume:
            meta = self.load_state(optimizer, scheduler)
            step, elapsed_before = meta["step"], meta.get("elapsed_s", 0.0)
            train_log.truncate_after(step)
            eval_log.truncate_after(step)
            print(f"[train] resumed at step {step}/{max_steps}", flush=True)
        else:                                             # fresh start: drop rows of an earlier attempt
            train_log.truncate_after(-1)
            eval_log.truncate_after(-1)
        if step == 0:
            ev = self.eval_loss(collator, bs)
            eval_log.row(step=0, eval_loss=round(ev["all"], 5), **{f"eval_{t}": round(ev[t], 5) for t in tracks})
            print(f"[train] step 0 eval loss {ev['all']:.4f} " + " ".join(f"{t} {ev[t]:.3f}" for t in tracks), flush=True)

        sampler = MicroBatches(len(self.train_ex), bs, cfg.seed, step * accum, (max_steps + 256) * accum)  # slack: fp16 overflow steps are skipped and retried
        batches = iter(make_loader(self.train_ex, collator, sampler, cfg.num_workers))
        self.model.train()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t_loop, steps_this_run = time.time(), 0
        win = {"loss": 0.0, "n": 0, "tokens": 0, "samples": 0, "t": time.time()}
        nonfinite = oom = skipped = 0
        stop_reason = "completed"

        def elapsed():
            return elapsed_before + (time.time() - t_start)

        while step < max_steps:
            if self.stop_signal:
                stop_reason = f"signal {self.stop_signal}"
                break
            if self.time_limit_h and elapsed() / 3600 > self.time_limit_h:
                stop_reason = "time limit"
                break
            try:
                step_loss, good = 0.0, 0
                for _ in range(accum):
                    batch = next(batches)
                    win["tokens"] += int(batch["attention_mask"].sum())
                    win["samples"] += int(batch["input_ids"].shape[0])
                    loss_sum, n = forward_loss(self.model, batch, self.device, self.dtype)
                    loss = loss_sum / max(n, 1) / accum
                    if not torch.isfinite(loss):
                        nonfinite += 1
                        if nonfinite >= MAX_NONFINITE:
                            raise FloatingPointError("loss was non-finite for too many micro-batches in a row")
                        continue
                    nonfinite = 0
                    (self.scaler.scale(loss) if self.scaler else loss).backward()
                    step_loss += float(loss.detach())
                    good += 1
                if good == 0:
                    optimizer.zero_grad(set_to_none=True)
                    skipped += 1
                    continue
                if self.scaler:
                    self.scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
                if not math.isfinite(grad_norm):
                    if self.scaler:                       # overflow at this scale: shrink it and retry the step
                        self.scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    skipped += 1
                    print(f"[train] step {step + 1}: non-finite gradient norm, step skipped", flush=True)
                    continue
                if self.scaler:
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            except torch.cuda.OutOfMemoryError:
                oom += 1
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f"[train] OOM at step {step + 1} ({oom}/{MAX_OOM_SKIPS}); batch skipped", flush=True)
                if oom >= MAX_OOM_SKIPS:
                    stop_reason = "repeated OOM"
                    break
                continue
            step += 1
            steps_this_run += 1
            win["loss"] += step_loss * accum / max(good, 1)
            win["n"] += 1
            if step % 10 == 0 or step in (1, max_steps):
                dt = time.time() - win["t"]
                per_step = (time.time() - t_loop) / steps_this_run
                eta_h = (max_steps - step) * per_step * STEP_OVERHEAD / 3600
                peak = torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None
                row = {"step": step, "epoch": round(step / steps_per_epoch, 4), "loss": round(win["loss"] / win["n"], 5),
                       "lr": scheduler.get_last_lr()[0], "grad_norm": round(grad_norm, 4),
                       "tokens_per_s": round(win["tokens"] / dt), "samples_per_s": round(win["samples"] / dt, 2),
                       "sec_per_step": round(per_step, 3), "elapsed_h": round(elapsed() / 3600, 3),
                       "eta_h": round(eta_h, 2), "cost_usd": round(elapsed() / 3600 * self.price, 2) if self.price else None,
                       "peak_mem_gb": round(peak, 2) if peak else None, "skipped": skipped + oom}
                train_log.row(**row)
                print(f"[train] step {step}/{max_steps} loss {row['loss']:.4f} lr {row['lr']:.2e} gn {grad_norm:.2f} "
                      f"{per_step:.2f}s/step {row['tokens_per_s']} tok/s eta {eta_h:.2f}h"
                      + (f" cost ${row['cost_usd']:.2f}" if self.price else ""), flush=True)
                win = {"loss": 0.0, "n": 0, "tokens": 0, "samples": 0, "t": time.time()}
            if step % cfg.eval_loss_every == 0 or step == max_steps:
                ev = self.eval_loss(collator, bs)
                eval_log.row(step=step, eval_loss=round(ev["all"], 5), **{f"eval_{t}": round(ev[t], 5) for t in tracks})
                print(f"[train] step {step} eval loss {ev['all']:.4f} " + " ".join(f"{t} {ev[t]:.3f}" for t in tracks),
                      flush=True)
            if step % cfg.devmini_every == 0 or step == max_steps:
                self.devmini(step)
            if step % cfg.save_state_every == 0 and step < max_steps:
                self.save_state(step, optimizer, scheduler, sizing, elapsed())

        train_log.close()
        eval_log.close()
        if step < max_steps:
            self.save_state(step, optimizer, scheduler, sizing, elapsed())
            dump_json(self.run / "train_interrupted.json", {"step": step, "max_steps": max_steps, "reason": stop_reason})
            print(f"[train] stopped at step {step}/{max_steps} ({stop_reason}); resume point saved. "
                  "Re-run the same command to continue.", flush=True)
            return {"stop_reason": stop_reason, "step": step}
        final = self.run / "checkpoints" / f"step_{step:05d}"
        summary = {"stop_reason": stop_reason, "steps": step, "max_steps": max_steps, "epochs": round(step / steps_per_epoch, 3),
                   "hours": round(elapsed() / 3600, 3), "cost_usd": round(elapsed() / 3600 * self.price, 2) if self.price else None,
                   "sizing": sizing, "final_adapter": str(final), "skipped_steps": skipped + oom,
                   "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if cuda else None,
                   "train_hash": cfg.train_hash()}
        dump_json(self.run / "train_done.json", summary)
        (self.run / "train_interrupted.json").unlink(missing_ok=True)
        print(f"[train] done: {step} steps in {summary['hours']:.2f} h; final adapter {final}", flush=True)
        return summary


# ----------------------------------------------------------------------------- data
def build_train_examples(rows_by_track, media, cfg: RunConfig) -> list:
    from ..sft.dataset import build_examples
    if cfg.train_rows_per_track:
        rows_by_track = {t: r[:cfg.train_rows_per_track] for t, r in rows_by_track.items()}
    if cfg.extra_train:                                   # extra rows are appended after the (possibly truncated) gold rows
        rows_by_track = {t: list(r) for t, r in rows_by_track.items()}
        extra = read_jsonl(cfg.extra_train)
        for row in extra:
            rows_by_track.setdefault(row.get("track", "en"), []).append({k: row[k] for k in ("id", "image", "question", "answer")})
        print(f"[train] {len(extra)} extra rows from {cfg.extra_train}", flush=True)
    examples, skipped = build_examples(rows_by_track, media)
    if skipped:
        print(f"[train] {skipped} train rows without an answer skipped", flush=True)
    return examples


def kernel_report() -> dict:
    """Which fast paths Qwen3.5's linear-attention layers will use (missing kernels = 10x slower training)."""
    import importlib
    out = {}
    for name in ("fla", "causal_conv1d", "flash_attn"):
        try:
            mod = importlib.import_module(name)
            out[name] = getattr(mod, "__version__", "installed")
        except Exception as exc:
            out[name] = f"missing ({type(exc).__name__})"
    return out


def main(argv=None):
    from .prepare import local_rows
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--media", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end run (12 steps) to validate the pod")
    ap.add_argument("--set", dest="overrides", action="append", default=[], help="config override key=value")
    ap.add_argument("--price-per-hour", type=float, default=float(os.environ.get("GPU_PRICE_PER_HOUR", "0") or 0))
    ap.add_argument("--time-limit-hours", type=float, default=0, help="stop cleanly (resumable) after this long")
    args = ap.parse_args(argv)
    cfg = with_overrides(SMOKE if args.smoke else RunConfig(), args.overrides)
    from dataclasses import replace
    cfg = replace(cfg, num_workers=max(0, min(cfg.num_workers, (os.cpu_count() or 2) - 1)))   # not in the train hash
    run = args.run_dir
    (run / "logs").mkdir(parents=True, exist_ok=True)
    if (run / "train_done.json").exists():
        print(f"[train] {run} already finished (train_done.json); nothing to do", flush=True)
        return 0
    cfg_path = run / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        if old["train_hash"] != cfg.train_hash() and (run / "state").exists():
            raise SystemExit(f"{run} holds a run with a different training config ({old['train_hash']}); "
                             "use a new --run-dir.")
    try:
        import torch
        from ..backends.qwen import load_qwen
        if not torch.cuda.is_available():
            raise SystemExit("No CUDA GPU visible.")
        if torch.cuda.get_device_capability(0)[0] < 8 and not cfg.four_bit and os.environ.get("MMCQA_ALLOW_FP16") != "1":
            raise SystemExit("This GPU has no native bf16 (needs Ampere or newer: A100, L40S, H100, RTX 30/40/50). "
                             "Set MMCQA_ALLOW_FP16=1 to train in fp16 with loss scaling (Kaggle T4).")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(cfg.seed)
        random.seed(cfg.seed)
        kernels = kernel_report()
        dump_json(run / "logs" / "kernels.json", kernels)
        print(f"[train] kernels: {kernels}", flush=True)
        dump_json(cfg_path, {"config": cfg.as_dict(), "train_hash": cfg.train_hash(), "kernels": kernels,
                             "environment": environment(), "argv": sys.argv})

        tracks = list(cfg.tracks)
        train_ex = build_train_examples({t: local_rows(args.data_dir, "train", t) for t in tracks}, args.media, cfg)
        lo, hi = cfg.eval_loss_rows
        from ..sft.dataset import build_examples
        eval_ex, _ = build_examples({t: local_rows(args.data_dir, "dev", t)[lo:hi] for t in tracks}, args.media)
        dlo, dhi = cfg.devmini_rows
        devmini = [it for t in tracks for it in make_items(local_rows(args.data_dir, "dev", t)[dlo:dhi], t, args.media)]
        overlap = {e["id"] for e in eval_ex} & {it["id"] for it in devmini}
        if overlap or dlo < S.EVAL_ROWS or lo < S.EVAL_ROWS:
            raise SystemExit("dev-mini and eval-loss slices must be disjoint from each other and from dev500.")
        print(f"[train] {len(train_ex)} train / {len(eval_ex)} eval-loss / {len(devmini)} dev-mini examples", flush=True)

        model, processor, dtype = load_qwen(cfg.four_bit)
        model = add_lora(model, cfg, run / "logs" / "lora_modules.txt")
        if cfg.init_adapter and not (run / "state" / "meta.json").exists():     # a resume loads its own state instead
            load_adapter_state(model, cfg.init_adapter)
            for p_ in model.parameters():
                if p_.requires_grad:
                    p_.data = p_.data.float()
            print(f"[train] initialised LoRA weights from {cfg.init_adapter}", flush=True)
        from ..sft.collate import SFTCollator
        collator = SFTCollator(processor)
        squash = lambda t: "".join(t.split())
        for ex in train_ex[:2]:                           # show exactly what is trained on
            lab = collator([ex])["labels"][0]
            shown = processor.tokenizer.decode(lab[lab != -100])
            print(f"[train] TRAIN TARGET: {shown!r}", flush=True)
            assert squash(shown) == squash(ex["answer"] + "<|im_end|>"), f"label masking mismatch: {shown!r}"
        trainer = Trainer(cfg, run, model, processor, dtype, torch.device("cuda"), train_ex, eval_ex, devmini,
                          args.price_per_hour, args.time_limit_hours)

        def on_signal(signum, _frame):
            trainer.stop_signal = signal.Signals(signum).name
            print(f"[train] received {trainer.stop_signal}: saving a resume point after this step", flush=True)
        signal.signal(signal.SIGTERM, on_signal)
        signal.signal(signal.SIGINT, on_signal)
        result = trainer.train()
        return 0 if result.get("stop_reason") == "completed" else 3
    except SystemExit:
        raise
    except BaseException as exc:
        import traceback
        dump_json(run / "train_failed.json", {"error_type": type(exc).__name__, "error": str(exc),
                                              "traceback": traceback.format_exc()})
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
