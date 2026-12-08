"""Dedicated machine-translation model for the pivot experiments: NLLB-200-distilled-600M (open weights), fully
fine-tuned in fp32 on (source, target) pairs where each pair carries its own language codes.
Question direction: native -> English. Answer direction: English -> native."""

import random
import time
from pathlib import Path

NLLB = "facebook/nllb-200-distilled-600M"
CODE = {"en": "eng_Latn", "hi": "hin_Deva", "ur": "urd_Arab", "msa": "arb_Arab", "arz": "arz_Arab", "ajp": "apc_Arab"}


class MT:
    def __init__(self, path=NLLB, checkpointing=False):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(NLLB)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path, dtype=torch.float32).cuda().eval()
        if checkpointing:
            self.model.gradient_checkpointing_enable()
            self.model.config.use_cache = False

    def translate(self, texts, src, tgt, batch_size=32, max_new_tokens=96, beams=4):
        import torch
        self.tok.src_lang = CODE[src]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [""] * len(texts)
        bos = self.tok.convert_tokens_to_ids(CODE[tgt])
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = self.tok([texts[i].strip() or "-" for i in idx], return_tensors="pt", padding=True,
                           truncation=True, max_length=160).to("cuda")
            with torch.inference_mode():
                gen = self.model.generate(**enc, forced_bos_token_id=bos, max_new_tokens=max_new_tokens,
                                          num_beams=beams)
            for i, g in zip(idx, self.tok.batch_decode(gen, skip_special_tokens=True)):
                out[i] = g.strip()
        return out

    def finetune(self, examples, *, epochs=3, lr=5e-5, batch=16, max_minutes=25.0, seed=2027, log=print, adafactor=False):
        """``examples``: (src_text, src_lang, tgt_text, tgt_lang). Returns a small summary dict."""
        import torch
        tok, model = self.tok, self.model
        enc = []
        for s, sl, t, tl in examples:
            tok.src_lang, tok.tgt_lang = CODE[sl], CODE[tl]
            e = tok(s, text_target=t, truncation=True, max_length=128)
            enc.append((e["input_ids"], e["labels"]))
        rng = random.Random(seed)
        if adafactor:
            from transformers.optimization import Adafactor
            opt = Adafactor(model.parameters(), lr=lr, scale_parameter=False, relative_step=False, warmup_init=False, weight_decay=0.0)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        steps_per_epoch = max(1, len(enc) // batch)
        total = max(1, int(steps_per_epoch * epochs))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total))) *
                                                  max(0.0, 1 - s / total))
        pad = tok.pad_token_id
        model.train()
        t0, step, hist = time.time(), 0, []
        while step < total:
            order = list(range(len(enc)))
            rng.shuffle(order)
            for b in range(0, len(order) - batch + 1, batch):
                if step >= total or (time.time() - t0) / 60 > max_minutes:
                    break
                chunk = [enc[i] for i in order[b:b + batch]]
                n = max(len(x) for x, _ in chunk)
                m = max(len(y) for _, y in chunk)
                ids = torch.tensor([x + [pad] * (n - len(x)) for x, _ in chunk]).cuda()
                att = (ids != pad).long()
                lab = torch.tensor([y + [-100] * (m - len(y)) for _, y in chunk]).cuda()
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0 or step == 1:
                    hist.append({"step": step, "loss": round(float(loss), 4), "min": round((time.time() - t0) / 60, 2)})
                    log(f"[mt] step {step}/{total} loss {hist[-1]['loss']}")
            else:
                continue
            break
        model.eval()
        return {"steps": step, "planned": total, "examples": len(enc), "history": hist,
                "minutes": round((time.time() - t0) / 60, 1)}

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)

    def close(self):
        import gc
        import torch
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


def chrf(hyp, ref):
    try:
        import sacrebleu
        return round(sacrebleu.corpus_chrf(hyp, [ref]).score, 2)
    except Exception:                                    # noqa: BLE001
        return None
