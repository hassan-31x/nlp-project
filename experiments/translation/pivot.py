"""Pivot experiments E20a / E20b (Kaggle, one GPU, small): does answering through English beat answering directly when each
language is handled independently (question -> English -> answer -> back), with open models only?
Translation uses a DEDICATED MT model (NLLB-200-distilled-600M, bmt/mt.py), fine-tuned in both directions:
question native->English and answer English->native.

  --exp 1  MENA (msa, arz, ajp): MT fine-tuned on gold parallel train pairs (same ids across tracks); the fine-tuned E4
           adapter answers in English. Direct baseline = E4's own answers on the same ids (local H100 predictions),
           plus a small sanity check that E4 on this GPU reproduces them (direct_check).
  --exp 2  New tracks hi, ur (Qwen never saw them): English side of the pairs from an open-weight teacher
           (qwen3.5-397b via OpenRouter, precomputed in inputs/teacher_en_*.jsonl), MT fine-tuned on it, a short VLM
           fine-tune on native + English rows (1-3 word format), then direct vs pivot (with fine-tuned and with
           zero-shot MT for the way back).
Outputs: <workdir>/predictions/<system>/dev_<track>.jsonl (+ intermediate files, MT chrF diagnostics in logs/).
"""

import argparse
import gc
import json
import random
import time
import zipfile
from pathlib import Path

from mmcqa_exp import data, prompts as MP, settings as S
from mmcqa_exp.postprocess import finalize
from mmcqa_exp.util import dump_json, read_jsonl, write_jsonl


V = S.VARIETY
ARABIC = ("msa", "arz", "ajp")
REV2 = "41c0b5b285778c1bbefceb14bacae683fcacfe9b"            # dataset revision that contains the country tracks
LANGS = {"hi": ("india", "Hindi"), "ur": ("pakistan", "Urdu")}


# ----------------------------------------------------------------------------- prompts
def p_short(question, lang):
    return f"{question.strip()}\nAnswer in {lang}, as briefly as possible."


# ----------------------------------------------------------------------------- helpers
def free():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def fetch(rev, region, split, names, media):
    """Unpack just ``names`` from archives/images_<region>_<split>.zip."""
    from huggingface_hub import hf_hub_download
    media = Path(media)
    media.mkdir(parents=True, exist_ok=True)
    todo = [n for n in sorted(set(names)) if not (media / n).is_file()]
    if not todo:
        return
    z = hf_hub_download(S.DATASET_REPO, f"archives/images_{region}_{split}.zip", repo_type="dataset", revision=rev)
    with zipfile.ZipFile(z) as zf:
        have = set(zf.namelist())
        for n in todo:
            if n in have:
                zf.extract(n, media)
    miss = [n for n in todo if not (media / n).is_file()]
    if miss:
        raise SystemExit(f"{len(miss)} images missing in {region}_{split}, e.g. {miss[0]}")


def load_split(rev, region_dir, split, track):
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(S.DATASET_REPO, f"qa/{region_dir}/{split}_{track}.jsonl", repo_type="dataset", revision=rev)
    return read_jsonl(Path(p))


def vlm_answer(backend, media, row, prompt, max_new):
    from PIL import Image
    with Image.open(Path(media) / row["image"]) as im:
        image = im.convert("RGB")
    res = backend.answer(image, prompt, max_new)
    ans, _ = finalize(res.get("raw_answer", ""), row["question"], hit_cap=bool(res.get("hit_max_new_tokens")))
    return ans


def write_preds(work, system, track, items):
    write_jsonl(Path(work) / "predictions" / system / f"dev_{track}.jsonl",
                [{"system": system, "track": track, "split": "dev", **it} for it in items])


def tick(msg, t0):
    print(f"[{(time.time() - t0) / 60:6.1f} min] {msg}", flush=True)


# ----------------------------------------------------------------------------- exp 1
def exp1(a, work, media, t0):
    from .mt import MT, chrf
    VAR = tuple(a.varieties.split(","))
    n_dev, n_pairs = a.n_dev, a.n_pairs
    train = {t: {r["id"]: r for r in load_split(S.DATASET_REVISION, "mena", "train", t)} for t in ("en",) + VAR}
    dev = {t: load_split(S.DATASET_REVISION, "mena", "dev", t)[a.dev_offset:a.dev_offset + n_dev] for t in VAR}
    ids = [i for i in train["en"] if all(i in train[v] for v in VAR)]
    random.Random(S.SEED).shuffle(ids)
    ids = ids[:n_pairs]
    held, ids = ids[:30], ids[30:]
    ex = []
    for v in VAR:
        for i in ids:
            ex.append((train[v][i]["question"], v, train["en"][i]["question"], "en"))     # question: variety -> English
            ex.append((train["en"][i]["answer"], "en", train[v][i]["answer"], v))         # answer: English -> variety
    data.fetch_images("dev", media, {r["image"] for t in dev for r in dev[t]})
    tick(f"exp1 data ready: {len(ex)} MT examples, {sum(map(len, dev.values()))} dev items", t0)

    big = a.mt_model != "facebook/nllb-200-distilled-600M"
    mt = MT(a.mt_model, checkpointing=big)
    def diag(tag):
        d = {}
        for v in VAR:
            hq = mt.translate([train[v][i]["question"] for i in held], v, "en")
            ha = mt.translate([train["en"][i]["answer"] for i in held], "en", v)
            d[v] = {"q_to_en_chrF": chrf(hq, [train["en"][i]["question"] for i in held]),
                    "a_from_en_chrF": chrf(ha, [train[v][i]["answer"] for i in held])}
        dump_json(work / "logs" / f"exp1_mt_{tag}.json", d)
        print(f"[exp1] MT {tag}: {d}", flush=True)
    diag("zero_shot")
    import torch
    try:
        summ = mt.finetune(ex, epochs=a.mt_epochs, max_minutes=a.mt_minutes, batch=8, lr=a.mt_lr, adafactor=big)
    except torch.OutOfMemoryError:
        print("[exp1] OOM at batch 8; retrying batch 3", flush=True)
        import gc
        gc.collect(); torch.cuda.empty_cache()
        summ = mt.finetune(ex, epochs=a.mt_epochs, max_minutes=a.mt_minutes, batch=3, lr=a.mt_lr, adafactor=big)
    dump_json(work / "logs" / "exp1_mt_train.json", summ)
    diag("finetuned")
    mt.save(work / "mt_model")
    q_en = {}
    for v in VAR:
        outs = mt.translate([r["question"] for r in dev[v]], v, "en")
        q_en[v] = [o or r["question"] for o, r in zip(outs, dev[v])]
        write_jsonl(work / "mt" / f"q_en_{v}.jsonl", [{"id": r["id"], "q": r["question"], "q_en": o}
                                                      for r, o in zip(dev[v], q_en[v])])
    mt.close()
    del mt
    free()
    tick("MT fine-tuned, dev questions translated", t0)

    from mmcqa_exp.backends.qwen import QwenBackend
    adapter = str(work / "adapters" / "E4")
    be = QwenBackend(adapter=adapter, four_bit=False).load()
    try:                                                  # fp16 weights can overflow; fall back to NF4 if so
        vlm_answer(be, media, dev[VAR[0]][0], MP.p_new(q_en[VAR[0]][0], "en"), 8)
    except Exception as exc:                              # noqa: BLE001
        print(f"[exp1] fp16 E4 failed ({exc}); reloading in NF4", flush=True)
        del be
        free()
        be = QwenBackend(adapter=adapter, four_bit=True).load()
    en_ans = {}
    for v in VAR:
        en_ans[v] = [vlm_answer(be, media, r, MP.p_new(q_en[v][n], "en"), S.QWEN_MAX_NEW_TOKENS)
                     for n, r in enumerate(dev[v])]
        write_jsonl(work / "mt" / f"a_en_{v}.jsonl", [{"id": r["id"], "a_en": x} for r, x in zip(dev[v], en_ans[v])])
        tick(f"E4 English answers for {v}", t0)
    chk = dev["msa"][:a.n_check] if "msa" in dev else []
    write_preds(work, "direct_check_E4", "msa",
                [{"id": r["id"], "question": r["question"],
                  "answer": vlm_answer(be, media, r, MP.p_new(r["question"], "msa"), S.QWEN_MAX_NEW_TOKENS)} for r in chk])
    tick("direct sanity check done", t0)
    del be
    free()
    mt = MT(str(work / "mt_model"))
    for v in VAR:
        outs = mt.translate(en_ans[v], "en", v, max_new_tokens=128)
        write_preds(work, a.pred_name, v,
                    [{"id": r["id"], "question": r["question"], "q_en": q_en[v][n], "a_en": en_ans[v][n],
                      "answer": o or en_ans[v][n]} for n, (r, o) in enumerate(zip(dev[v], outs))])
    tick("exp1 finished", t0)


# ----------------------------------------------------------------------------- exp 2
def train_vlm(model, processor, dtype, examples, work, *, minutes, lr=2e-4):
    import torch
    from transformers import get_cosine_schedule_with_warmup
    from mmcqa_exp.sft.collate import SFTCollator
    from mmcqa_exp.sft.configs import SFTConfig
    from mmcqa_exp.sft.train import autocast_for, batches_forever, forward_loss, make_optimizer, prepare_lora

    cfg = SFTConfig("vlm2", lr=lr, per_device_bs=4, grad_accum=4)
    model = prepare_lora(model, cfg, work / "logs")
    collator = SFTCollator(processor)
    it = batches_forever(examples, collator, cfg.per_device_bs, S.SEED, 2)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = make_optimizer(params, cfg)
    max_steps = max(2, len(examples) // cfg.effective_batch)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * max_steps)), max_steps)
    scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None
    ctx, device = autocast_for(dtype), model.device
    model.train()
    t1, hist, run = time.time(), [], []
    for step in range(1, max_steps + 1):
        if (time.time() - t1) / 60 > minutes:
            print(f"[vlm] time cap after {step - 1} steps", flush=True)
            break
        sl = 0.0
        for _ in range(cfg.grad_accum):
            batch = next(it)
            tot, n = forward_loss(model, batch, device, dtype, ctx)
            loss = tot / max(n, 1) / cfg.grad_accum
            if not torch.isfinite(loss):
                continue
            (scaler.scale(loss) if scaler else loss).backward()
            sl += float(loss.detach())
        if scaler:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        run.append(sl)
        if step % 5 == 0 or step == 1:
            hist.append({"step": step, "loss": round(sum(run) / len(run), 4), "min": round((time.time() - t1) / 60, 2)})
            print(f"[vlm] step {step}/{max_steps} loss {hist[-1]['loss']} {(time.time() - t1) / step:.1f}s/step", flush=True)
            run = []
    model.eval()
    model.config.use_cache = True
    try:
        model.gradient_checkpointing_disable()
    except Exception:                                    # noqa: BLE001
        pass
    dump_json(work / "logs" / "exp2_vlm_train.json", {"steps": step, "max_steps": max_steps, "history": hist})
    return model


def teacher_rows(t):
    here = Path(__file__).resolve().parents[1] / "inputs" / f"teacher_en_{t}.jsonl"
    return {r["id"]: r for r in read_jsonl(here)}


def exp2(a, work, media, t0):
    from .mt import MT, chrf
    rng = random.Random(S.SEED)
    rows, teach = {}, {}
    for t, (country, _) in LANGS.items():
        allr = load_split(REV2, country, "dev", t)
        dev, pool = allr[:a.n_dev], allr[100:100 + a.n_train]          # eval = dev 0..n_dev-1; train = dev 100.. (disjoint)
        teach[t] = teacher_rows(t)
        pool = [r for r in pool if r["id"] in teach[t] and teach[t][r["id"]]["q_en"] and teach[t][r["id"]]["a_en"]]
        rows[t] = (dev, pool)
        fetch(REV2, f"{country}_{t}", "dev", {r["image"] for r in dev + pool}, media)
    tick("exp2 data ready (teacher English translations loaded)", t0)

    held = {t: rows[t][1][:30] for t in LANGS}
    ex = []
    for t in LANGS:
        for r in rows[t][1][30:]:
            T = teach[t][r["id"]]
            ex.append((r["question"], t, T["q_en"], "en"))                 # question: native -> English
            ex.append((T["a_en"], "en", r["answer"], t))                   # answer: English -> native
    mt = MT()
    def diag(tag, model):
        d = {}
        for t in LANGS:
            hq = model.translate([r["question"] for r in held[t]], t, "en")
            ha = model.translate([teach[t][r["id"]]["a_en"] for r in held[t]], "en", t)
            d[t] = {"q_to_en_chrF_vs_teacher": chrf(hq, [teach[t][r["id"]]["q_en"] for r in held[t]]),
                    "a_from_en_chrF_vs_native": chrf(ha, [r["answer"] for r in held[t]])}
        dump_json(work / "logs" / f"exp2_mt_{tag}.json", d)
        print(f"[exp2] MT {tag}: {d}", flush=True)
    diag("zero_shot", mt)
    summ = mt.finetune(ex, epochs=a.mt_epochs, max_minutes=a.mt_minutes)
    dump_json(work / "logs" / "exp2_mt_train.json", summ)
    diag("finetuned", mt)
    mt.save(work / "mt_model")
    q_dev = {}
    for t in LANGS:
        outs = mt.translate([r["question"] for r in rows[t][0]], t, "en")
        q_dev[t] = [o or r["question"] for o, r in zip(outs, rows[t][0])]
    mt.close()
    del mt
    free()
    tick("MT fine-tuned, dev questions translated", t0)

    from mmcqa_exp.backends.qwen import QwenBackend, load_qwen
    model, processor, dtype = load_qwen(True)
    examples = []
    for t, (_, lang) in LANGS.items():
        for r in rows[t][1]:
            T = teach[t][r["id"]]
            examples.append({"id": r["id"], "track": t, "image": str(media / r["image"]),
                             "prompt": p_short(r["question"], lang), "answer": r["answer"]})
            examples.append({"id": r["id"], "track": t, "image": str(media / r["image"]),
                             "prompt": p_short(T["q_en"], "English"), "answer": T["a_en"]})
    rng.shuffle(examples)
    print(f"[exp2] VLM fine-tune on {len(examples)} examples", flush=True)
    model = train_vlm(model, processor, dtype, examples, work, minutes=a.vlm_minutes)
    be = QwenBackend.from_loaded(model, processor, dtype)
    tick("VLM fine-tuned", t0)

    en_ans, direct = {}, {}
    for t, (_, lang) in LANGS.items():
        dev = rows[t][0]
        direct[t] = [vlm_answer(be, media, r, p_short(r["question"], lang), 32) for r in dev]
        en_ans[t] = [vlm_answer(be, media, r, p_short(q_dev[t][n], "English"), 32) for n, r in enumerate(dev)]
        write_preds(work, "direct_ft", t, [{"id": r["id"], "question": r["question"], "answer": x}
                                           for r, x in zip(dev, direct[t])])
        tick(f"answers {t}", t0)
    del be, model
    free()

    for system, path in (("pivot_ft_mt", work / "mt_model"), ("pivot_zero_shot_mt", None)):
        m = MT(str(path)) if path else MT()
        for t in LANGS:
            dev = rows[t][0]
            outs = m.translate(en_ans[t], "en", t, max_new_tokens=48)
            qz = q_dev[t]
            write_preds(work, system, t, [{"id": r["id"], "question": r["question"], "q_en": qz[n], "a_en": en_ans[t][n],
                                           "answer": outs[n] or en_ans[t][n]} for n, r in enumerate(dev)])
        m.close()
        del m
        free()
    tick("exp2 finished", t0)


def stage_adapter(work):
    import glob
    import shutil
    dest = work / "adapters" / "E4"
    hits = glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
    if not hits:
        raise SystemExit("E4 adapter dataset not attached")
    shutil.copytree(Path(hits[0]).parent, dest, dirs_exist_ok=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, required=True)
    ap.add_argument("--workdir", type=Path, default=Path("/kaggle/working/results"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-dev", type=int, default=100)
    ap.add_argument("--n-pairs", type=int, default=830, help="exp1: translator train items per variety (+30 held out)")
    ap.add_argument("--n-train", type=int, default=500, help="exp2: dev rows per language used for fine-tuning")
    ap.add_argument("--n-check", type=int, default=40)
    ap.add_argument("--mt-minutes", type=float, default=25.0)
    ap.add_argument("--mt-epochs", type=float, default=3.0)
    ap.add_argument("--varieties", default="msa,arz,ajp")
    ap.add_argument("--dev-offset", type=int, default=0)
    ap.add_argument("--mt-model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--mt-lr", type=float, default=3e-5)
    ap.add_argument("--pred-name", default="pivot_e4")
    ap.add_argument("--vlm-minutes", type=float, default=75.0)
    a = ap.parse_args(argv)
    if a.smoke:
        a.n_dev, a.n_pairs, a.n_train, a.n_check = 4, 40, 70, 3
        a.mt_minutes = a.vlm_minutes = 2.0
    work = a.workdir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    media = S.kaggle_media_dir()
    t0 = time.time()
    if a.exp == 1:
        stage_adapter(work)
        exp1(a, work, media, t0)
    else:
        exp2(a, work, media, t0)


if __name__ == "__main__":
    main()
