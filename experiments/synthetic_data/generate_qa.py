"""Stage S2+S4 in one call (plan 17): per Commons photo, an OPEN-weight VLM via OpenRouter does
 (1) the OASIS Listing-5 suitability/category/description check and (2) the Listing-6 open-ended QA (2 pairs) in MMCQA's style.
Runs in a Kaggle CPU kernel next to the images. Resumable (previous output attached as a dataset), hard cost cap, per-image JSONL.
Set OPENROUTER_API_KEY in the Kaggle environment."""
import base64, glob, io, json, os, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import requests
from PIL import Image

T0 = time.time()
MODE = os.environ.get("OR_MODE", "FULL")             # CALIB (60 gold items, several models) | FULL
MODEL = os.environ.get("OR_MODEL", "qwen/qwen3-vl-235b-a22b-instruct")
CAP_USD = float(os.environ.get("OR_CAP", "8"))
MAX_IMAGES = int(os.environ.get("OR_N", "12500"))
BUDGET_H = 10.0
KEY = os.environ["OPENROUTER_API_KEY"]
OUT = "/kaggle/working/or_out"; os.makedirs(OUT, exist_ok=True)

PROMPT = """You are an AI assistant specializing in image analysis and Visual Question Answering (VQA) for benchmarking and training multilingual models on culturally grounded images from the Arab world.
Context for this image: country = {country}; category = {category}; subcategory = {subcategory}. Source title: "{title}". Source description (may be partial): "{desc}".

STEP 1 - Assess the image.
- image_category: one of Photograph | Illustration | Advertisement | Screenshot | Meme/Text overlay | Chart/Infographic | Other.
- suitable: true only if it is a clear real photograph relevant to its subcategory with nothing inappropriate (no logos-only, maps, diagrams, text-only pages, collages).
- description: a concise objective description (about 30 words).

STEP 2 - If suitable, write 2 open-ended Q&A pairs about the image, like crowd-sourced cultural VQA:
- Question: natural, conversational, one sentence, 8-16 words. Prefer knowledge-based questions (name or identify the landmark, dish, garment, instrument, event, flag, vehicle, activity and what it signifies) and at most one common-sense question. Do not ask about text you cannot read.
- Answer: factually correct, 1-2 complete sentences, 18-28 words, starts naturally (e.g. "The image shows ...", "The building is ...", "The dish is ..."), names the specific entity when it can be identified from the image or the source title/description, and adds one short piece of cultural or functional context. Never invent names you cannot support; if unsure, describe generally instead of guessing.
- semantic_focus from: Location and Place Identification; Scene Interpretation and Context; Architectural Features and Functions; Cultural Significance and Heritage; Traditional Clothing and Attire; Tourism and Cultural Activities; Event and Activity Type; Objects, Animals, and Food Recognition; National Symbols and Identity; Visual Attributes; Recreational Activities and Facilities.
All text in native-sounding English. Return JSON only:
{{"image_category": "...", "suitable": true, "description": "...", "qa": [{{"question": "...", "answer": "...", "cognitive_focus": "knowledge-based|common sense-based", "semantic_focus": ["..."]}}]}}"""

spent = [0.0]; lock = threading.Lock()


def b64(path, side=768):
    im = Image.open(path).convert("RGB"); im.thumbnail((side, side)); b = io.BytesIO(); im.save(b, "JPEG", quality=85)
    return base64.b64encode(b.getvalue()).decode()


def call(model, image_path, meta):
    if spent[0] > CAP_USD:
        raise SystemExit("cost cap hit")
    text = PROMPT.format(country=meta["country"], category=meta["category"], subcategory=meta["subcategory"],
                         title=re.sub(r"^File:|\.jpe?g$", "", meta["title"], flags=re.I), desc=(meta.get("commons_desc") or "")[:300])
    body = {"model": model, "temperature": 0.4, "max_tokens": 700, "reasoning": {"enabled": False}, "usage": {"include": True},
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64(image_path)}},
                                                      {"type": "text", "text": text}]}]}
    err = ""
    for a in range(4):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": "Bearer " + KEY}, json=body, timeout=180).json()
            with lock:
                spent[0] += (r.get("usage") or {}).get("cost", 0) or 0
            return r["choices"][0]["message"]["content"].strip(), (r.get("usage") or {})
        except Exception as e:
            err = repr(e)[:200] + str(r)[:200] if "r" in dir() else repr(e)[:200]; time.sleep(3 * (a + 1))
    return "ERROR " + err, {}


def run(model, items, tag):
    path = f"{OUT}/{tag}.jsonl"
    done = set()
    for p in glob.glob(f"/kaggle/input/**/or_out/{tag}.jsonl", recursive=True) + ([path] if os.path.exists(path) else []):
        done |= {json.loads(l)["key"] for l in open(p)}
    if glob.glob(f"/kaggle/input/**/or_out/{tag}.jsonl", recursive=True) and not os.path.exists(path):
        for p in glob.glob(f"/kaggle/input/**/or_out/{tag}.jsonl", recursive=True):
            open(path, "a").write(open(p).read())
    f = open(path, "a"); n = [0]
    todo = [it for it in items if it["key"] not in done]
    print(tag, model, len(todo), "to do,", len(done), "done", flush=True)

    def work(it):
        if time.time() - T0 > BUDGET_H * 3600 or spent[0] > CAP_USD:
            return
        raw, usage = call(model, it["path"], it["meta"])
        with lock:
            f.write(json.dumps({"key": it["key"], "model": model, "raw": raw, "usage": usage, "meta": it["meta"]}, ensure_ascii=False) + "\n"); f.flush()
            n[0] += 1
            if n[0] % 100 == 0:
                print(f"{tag} {n[0]}/{len(todo)} spent ${spent[0]:.2f} {(time.time()-T0)/60:.0f} min", flush=True)
    with ThreadPoolExecutor(int(os.environ.get("OR_THREADS", "12"))) as ex:
        list(ex.map(work, todo))
    print(tag, "done, spent", round(spent[0], 3), flush=True)


if MODE == "CALIB":
    import zipfile
    from huggingface_hub import hf_hub_download
    rows = [json.loads(l) for l in open(hf_hub_download("QCRI/MMCQA-SemEval27", "qa/mena/train_en.jsonl", repo_type="dataset"))]
    random.Random(17).shuffle(rows); rows = rows[:60]
    zp = hf_hub_download("QCRI/MMCQA-SemEval27", "archives/images_mena_train.zip", repo_type="dataset")
    os.makedirs("/kaggle/temp/cal", exist_ok=True)
    with zipfile.ZipFile(zp) as zf:
        names = set(zf.namelist()); items = []
        for r in rows:
            n = r["image"] if r["image"] in names else next(x for x in names if x.endswith(os.path.basename(r["image"])))
            p = f"/kaggle/temp/cal/{r['id']}.jpg"; open(p, "wb").write(zf.read(n))
            items.append({"key": r["id"], "path": p, "meta": {"country": "an Arab country", "category": "n/a", "subcategory": "n/a", "title": "", "commons_desc": "", "gold_q": r["question"], "gold_a": r["answer"]}})
    for m in os.environ.get("OR_MODELS", "google/gemma-4-31b-it,qwen/qwen3-vl-235b-a22b-instruct,qwen/qwen3.5-35b-a3b").split(","):
        run(m, items, "calib_" + m.split("/")[-1])
else:
    import collections
    metas = []
    for src in glob.glob("/kaggle/input/**/synth_src/meta.jsonl", recursive=True):
        base = os.path.dirname(src)
        for l in open(src):
            m = json.loads(l); m["_p"] = f"{base}/images/{m['sha']}.jpg"
            if os.path.exists(m["_p"]): metas.append(m)
    random.Random(5).shuffle(metas)
    per = collections.Counter(); sel = []
    cap_sub = int(os.environ.get("OR_SUBCAP", "9999"))
    for m in metas:   # balance: cap per (country, subcategory)
        k = (m.get("country"), m.get("subcategory"))
        if per[k] < cap_sub: per[k] += 1; sel.append(m)
    metas = sel[:MAX_IMAGES]; print("images selected", len(metas), flush=True)
    items = [{"key": m["sha"], "path": m["_p"], "meta": m} for m in metas]
    run(MODEL, items, "gen_" + MODEL.split("/")[-1])
print("DONE", round((time.time() - T0) / 60, 1), "min, spent", round(spent[0], 2), flush=True)
