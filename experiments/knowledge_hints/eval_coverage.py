"""Coverage check for the knowledge base (plan 15, step 1.1): no E4, no GPU.

Q1. Ceiling: how many dev500 (English) items have a KB card whose title appears in the GOLD answer (the KB knows the entity)?
Q2. Image retrieval: SigLIP-2 zero-shot, image -> card text ("title: description"). Is the entity card in the top-1 / top-5?
    A hit = a retrieved card title appears (as a phrase) in the gold answer. Controls: shuffled images (chance level).
Q3. Same on the 150 items with an extracted gold entity (R0 hints), fuzzy title match.
Q4. Does the question already name the entity (string match of KB titles in the question)?
Usage: python eval_coverage.py [--model google/siglip2-base-patch16-224]
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="google/siglip2-base-patch16-224")
ap.add_argument("--rows", type=int, default=500)
ap.add_argument("--media", type=Path, required=True)
ap.add_argument("--hints", type=Path, required=True)
args = ap.parse_args()

from mmcqa_exp import data
rows = data.load_rows("dev", "en")[:args.rows]
gold = {r["id"]: r["answer"] for r in rows}
hints = {h["id"]: h["entity"] for h in map(json.loads, open(args.hints))}
cards = [json.loads(l) for l in open(HERE / "cards.jsonl")]
print(len(cards), "cards;", len(rows), "dev items", flush=True)


def key(t):
    t = re.sub(r"\(.*?\)", "", t).strip().lower()
    t = re.sub(r"^(the|al-|el-)\s*", "", t)
    return re.sub(r"\s+", " ", t)


def norm(s):
    return " " + re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())) + " "


keys = [key(c["title"]) for c in cards]
usable = [i for i, k in enumerate(keys) if len(k) >= 5 and " " + k + " " not in {" the ", " old "}]
print(len(usable), "cards with a usable title key", flush=True)
ans = {r["id"]: norm(gold[r["id"]]) for r in rows}
qs = {r["id"]: norm(r["question"]) for r in rows}


def appears(k, text):
    return (" " + re.sub(r"[^\w\s]", " ", k) + " ") in text


# Q1 / Q4: ceiling and question-names-entity
ceil = {r["id"]: [i for i in usable if appears(keys[i], ans[r["id"]])] for r in rows}
qhit = {r["id"]: [i for i in usable if appears(keys[i], qs[r["id"]])] for r in rows}
print(f"Q1 ceiling: gold answer contains a KB title for {np.mean([bool(v) for v in ceil.values()]):.3f} of items", flush=True)
print(f"Q4: question text contains a KB title for {np.mean([bool(v) for v in qhit.values()]):.3f} of items", flush=True)

# Q2: SigLIP-2 retrieval
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor
proc = AutoProcessor.from_pretrained(args.model); model = AutoModel.from_pretrained(args.model).eval()
tag = "" if "base" in args.model else "_" + args.model.split("/")[-1]
tf, imf = HERE / f"txt_emb{tag}.npy", HERE / f"img_emb_dev{tag}.npy"
if tf.exists() and np.load(tf).shape[0] == len(cards):
    T = np.load(tf)
else:
    texts = [f"{c['title']}: {c['desc']}" if c.get("desc") else c["title"] for c in cards]
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), 128):
            enc = proc(text=texts[i:i + 128], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            e = model.get_text_features(**enc)
            out.append(torch.nn.functional.normalize(e, dim=-1).numpy())
            if (i // 128) % 10 == 0:
                print("text", i, flush=True)
    T = np.concatenate(out); np.save(tf, T)
if imf.exists() and np.load(imf).shape[0] == len(rows):
    I = np.load(imf)
else:
    out = []
    with torch.inference_mode():
        for i in range(0, len(rows), 32):
            ims = [Image.open(args.media / r["image"]).convert("RGB") for r in rows[i:i + 32]]
            e = model.get_image_features(**proc(images=ims, return_tensors="pt"))
            out.append(torch.nn.functional.normalize(e, dim=-1).numpy())
            if (i // 32) % 5 == 0:
                print("img", i, flush=True)
    I = np.concatenate(out); np.save(imf, I)
S = I @ T[usable].T
order = np.argsort(-S, axis=1)
ids = [r["id"] for r in rows]


def rates(order_rows, k):
    hit = []
    for n, rid in enumerate(ids):
        top = [usable[j] for j in order_rows[n][:k]]
        hit.append(any(appears(keys[i], ans[rid]) for i in top))
    return np.array(hit)


has = np.array([bool(ceil[r]) for r in ids])
rng = np.random.default_rng(0)
perm = rng.permutation(len(ids))
for k in (1, 5, 10):
    h = rates(order, k); hs = rates(order[perm], k)
    print(f"Q2 top-{k}: hit {h.mean():.3f} (among items the KB knows: {h[has].mean() if has.any() else 0:.3f}; "
          f"shuffled-image control {hs.mean():.3f})", flush=True)

# Q3: hint subset, fuzzy
def fuzzy(h, title):
    a, b = key(h), key(title)
    return len(b) >= 4 and (b in a or a in b) and len(a) >= 4
sub = [n for n, rid in enumerate(ids) if rid in hints]
named = [n for n in sub if not re.search(r"\b(mosque|traditional|ceremony|building|flag|event|architecture|attire|garment|market|festival|ritual|old city|competition|performance|plaza|archway|courtyard|minaret|fortress|desert|elections?)\b", hints[ids[n]].lower()) or len(hints[ids[n]].split()) >= 3 and hints[ids[n]][0].isupper()]
for tag, group in (("all 150", sub), ("named-looking", named)):
    for k in (1, 5):
        hit = np.mean([any(fuzzy(hints[ids[n]], cards[usable[j]]["title"]) for j in order[n][:k]) for n in group])
        kb = np.mean([any(fuzzy(hints[ids[n]], cards[i]["title"]) for i in usable) for n in group])
        print(f"Q3 {tag} (n={len(group)}) top-{k}: {hit:.3f}  | KB contains the entity: {kb:.3f}", flush=True)
json.dump({"ids": ids, "top10": [[cards[usable[j]]["title"] for j in order[n][:10]] for n in range(len(ids))],
           "top10_scores": [[float(S[n][j]) for j in order[n][:10]] for n in range(len(ids))]},
          open(HERE / f"dev500_en_top10{tag}.json", "w"), ensure_ascii=False)
print("saved dev500_en_top10.json", flush=True)
