"""Stage S1 of the synthetic-English pipeline (research/17_synthetic_english_plan.md): source culturally grounded MENA photos.

Replicates OASIS / EverydayMMQA steps 2.1-2.2 (arXiv 2510.06371) with a free, licence-clean source: Wikimedia Commons search
(CC / public-domain only, like the paper's cc_publicdomain / cc_attribute / cc_sharealike filter), per country x subcategory of the
paper's 9-category / 31-subcategory taxonomy, 18 Arab countries. Keeps JPEG photos >= 500 px, downloads a 1024 px rendition,
names files by sha256 of bytes (as OASIS does), and drops near-duplicates of ANY MMCQA MENA image (train, dev, devtest) by
perceptual hash so nothing from the evaluation sets leaks into training.

Runs as a CPU-only Kaggle script (no GPU quota). Resumable: if a previous version's output is attached under /kaggle/input,
already-searched queries and downloaded files are reused. Hard time budget so the run always ends cleanly and saves output.
Outputs (/kaggle/working/synth_src): images/<sha>.jpg, meta.jsonl, rejected.jsonl, stats.json, searched.json
"""
import glob, hashlib, html, io, json, os, re, shutil, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor

import subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "imagehash"], check=False)
import imagehash, requests
from PIL import Image

T0 = time.time()
SMOKE = False                                               # set True by the smoke kernel copy
BUDGET_H = 0.3 if SMOKE else 10.5
PER_CELL = 4 if SMOKE else 90                               # max kept images per (country, subcategory)
import numpy as np
OUT = "/kaggle/working/synth_src"; IMG = f"{OUT}/images"
os.makedirs(IMG, exist_ok=True)
UA = {"User-Agent": "mmcqa-synth-research/0.1 (academic shared-task research; non-commercial)"}
API = "https://commons.wikimedia.org/w/api.php"
S = requests.Session(); S.headers.update(UA)

COUNTRIES = {"Algeria": "Algerian", "Bahrain": "Bahraini", "Egypt": "Egyptian", "Iraq": "Iraqi", "Jordan": "Jordanian",
             "Kuwait": "Kuwaiti", "Lebanon": "Lebanese", "Libya": "Libyan", "Morocco": "Moroccan", "Oman": "Omani",
             "Palestine": "Palestinian", "Qatar": "Qatari", "Saudi Arabia": "Saudi", "Sudan": "Sudanese", "Syria": "Syrian",
             "Tunisia": "Tunisian", "United Arab Emirates": "Emirati", "Yemen": "Yemeni"}
# OASIS taxonomy: 9 categories, 31 subcategories (paper Fig. 2, Tables 8-9). Values = Commons search keyword templates.
TAX = {
 "Culture, Arts & Entertainment": {
   "Film & Animation": ["{D} cinema", "film festival {C}", "cinema {C}"],
   "Music": ["{D} music band", "{D} traditional music instrument", "concert {C}"],
   "Traditional Arts & Crafts": ["{D} handicraft", "{D} pottery", "{D} carpet weaving", "calligraphy {C}"],
   "Festivals & Celebrations": ["festival {C}", "national day celebration {C}", "{D} wedding"],
   "Modern Culture & Trends": ["shopping mall {C}", "modern art {C}", "street art {C}"]},
 "People, Society & Education": {
   "People & Everyday Life": ["street life {C}", "people {C} market", "{D} family"],
   "Social Interaction": ["{D} coffee gathering", "majlis {C}", "people talking {C}"],
   "Community & Civic Life": ["university {C}", "school {C}", "public square {C}"],
   "Occupations & Careers": ["{D} fisherman", "craftsman {C}", "street vendor {C}"],
   "Healthcare & Well-being": ["hospital {C}", "pharmacy {C}", "hammam {C}"]},
 "Religion & Spirituality": {
   "Places of Worship": ["mosque {C}", "church {C}", "shrine {C}"],
   "Holy Texts & Scriptures": ["quran manuscript {C}", "islamic calligraphy {C}", "manuscript {C}"],
   "Spiritual Practices": ["prayer mosque {C}", "sufi {C}", "pilgrimage {C}"],
   "Rituals & Ceremonies": ["eid {C}", "ramadan {C}", "{D} ceremony"]},
 "History, Geography & National Identity": {
   "Heritage & History": ["archaeological site {C}", "ancient ruins {C}", "fort {C}"],
   "Historical Narratives": ["museum {C}", "historic monument {C}", "old town {C}"],
   "Geography & Cultural Regions": ["desert {C}", "oasis {C}", "mountains {C}", "coast {C}"],
   "National Symbols & Flags": ["flag of {C}", "{D} national emblem", "{D} currency"]},
 "Food & Cooking": {
   "Traditional & Regional Cuisines": ["{D} cuisine", "{D} dish", "{D} food"],
   "Beverages": ["{D} tea", "{D} coffee", "juice {C}"],
   "Cooking & Eating Customs": ["{D} bread", "{D} sweets", "restaurant {C}"]},
 "Objects, Materials & Clothing": {
   "Clothing & Fashion": ["{D} traditional clothing", "{D} dress", "{D} costume"],
   "Everyday Objects": ["{D} lantern", "souk goods {C}", "{D} jewelry"]},
 "Sports & Recreation": {
   "Traditional Sports": ["camel racing {C}", "falconry {C}", "horse {C} festival"],
   "Outdoor Activities": ["beach {C}", "park {C}", "hiking {C}"],
   "eSports & Gaming": ["gaming {C}", "stadium {C}", "football {C}"]},
 "Geography, Buildings & Landmarks": {
   "Famous Landmarks": ["landmark {C}", "tower {C}", "palace {C}"],
   "Architecture & Design": ["{D} architecture", "traditional house {C}", "skyline {C}"]},
 "Vehicles & Transportation": {
   "Air Travel": ["airport {C}", "{D} airline aircraft", "airways {C}"],
   "Public Transport": ["bus {C}", "metro {C}", "taxi {C}"],
   "Water Transport": ["dhow {C}", "boat {C}", "port {C}"]},
}
BAD_TITLE = re.compile(r"(map|logo|diagram|chart|coat of arms|stamp|banknote scan|svg|plan of|locator|flag map|screenshot)", re.I)
OK_LIC = re.compile(r"^(cc0|cc[- ]by|cc[- ]by[- ]sa|public domain|pd)", re.I)


def call(params, tries=6):
    p = {"format": "json", "formatversion": "2", **params}
    for k in range(tries):
        try:
            r = S.get(API, params=p, timeout=60)
            if r.status_code == 200:
                return r.json()
            time.sleep(3 * (k + 1))
        except requests.RequestException:
            time.sleep(3 * (k + 1))
    return {}


def strip(h):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h or ""))).strip()


# ---------- resume state ----------
meta, searched, seen_titles = [], {}, set()
for prev in glob.glob("/kaggle/input/**/synth_src/meta.jsonl", recursive=True):
    pdir = os.path.dirname(prev)
    for line in open(prev):
        m = json.loads(line)
        src = f"{pdir}/images/{m['sha']}.jpg"
        if os.path.exists(src) and not os.path.exists(f"{IMG}/{m['sha']}.jpg"):
            shutil.copy(src, f"{IMG}/{m['sha']}.jpg")
        if os.path.exists(f"{IMG}/{m['sha']}.jpg"):
            meta.append(m); seen_titles.add(m["title"])
    sp = f"{pdir}/searched.json"
    if os.path.exists(sp):
        searched.update(json.load(open(sp)))
    print("resumed", len(meta), "images,", len(searched), "queries from", pdir, flush=True)

# ---------- MMCQA perceptual hashes (train + dev + devtest), for leak-proof dedupe ----------
from huggingface_hub import hf_hub_download
mm_hash = []
for split in (("dev",) if SMOKE else ("train", "dev", "devtest")):
    z = hf_hub_download("QCRI/MMCQA-SemEval27", f"archives/images_mena_{split}.zip", repo_type="dataset")
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if n.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                try:
                    im = Image.open(io.BytesIO(zf.read(n))).convert("RGB")
                    mm_hash.append((imagehash.phash(im), imagehash.dhash(im), split))
                except Exception:
                    pass
    print(split, "hashed; total", len(mm_hash), f"{(time.time()-T0)/60:.1f} min", flush=True)
PH = np.stack([h[0].hash.flatten() for h in mm_hash]); DH = np.stack([h[1].hash.flatten() for h in mm_hash])


def near_mmcqa(ph, dh):
    hit = np.nonzero(((PH != ph.hash.flatten()).sum(1) <= 10) & ((DH != dh.hash.flatten()).sum(1) <= 12))[0]
    return mm_hash[hit[0]][2] if len(hit) else None


# ---------- search ----------
lock = threading.Lock()
rej = open(f"{OUT}/rejected.jsonl", "a")
cells = [(c, d, cat, sub, qs) for c, d in COUNTRIES.items() for cat, subs in TAX.items() for sub, qs in subs.items()]
if SMOKE:
    cells = cells[:3] + cells[-2:]
print(len(cells), "cells", flush=True)


def search_cell(cell):
    c, d, cat, sub, qs = cell
    found = []
    for tpl in qs:
        q = tpl.format(C=c, D=d)
        key = f"{c}|{sub}|{q}"
        if key in searched:
            found += searched[key]; continue
        res = call({"action": "query", "generator": "search", "gsrnamespace": "6", "gsrsearch": q + " filetype:bitmap",
                    "gsrlimit": "50", "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": "1024"})
        hits = []
        for p in (res.get("query", {}) or {}).get("pages", []):
            ii = (p.get("imageinfo") or [{}])[0]
            em = ii.get("extmetadata", {}) or {}
            lic = strip((em.get("LicenseShortName") or {}).get("value", ""))
            if ii.get("mime") != "image/jpeg" or min(ii.get("width", 0), ii.get("height", 0)) < 500:
                continue
            if BAD_TITLE.search(p["title"]) or not OK_LIC.search(lic):
                continue
            hits.append({"title": p["title"], "thumb": ii.get("thumburl") or ii.get("url"), "page": ii.get("descriptionurl"),
                         "license": lic, "artist": strip((em.get("Artist") or {}).get("value", ""))[:120],
                         "commons_desc": strip((em.get("ImageDescription") or {}).get("value", ""))[:500],
                         "commons_cats": strip((em.get("Categories") or {}).get("value", ""))[:300],
                         "query": q, "country": c, "category": cat, "subcategory": sub})
        with lock:
            searched[key] = hits
        found += hits
        time.sleep(0.5)
    return cell, found


def fetch(h):
    for k in range(4):
        try:
            r = S.get(h["thumb"], timeout=60)
            if r.status_code == 200 and len(r.content) > 15000:
                return r.content
            if r.status_code == 429:
                time.sleep(10 * (k + 1)); continue
            return None
        except requests.RequestException:
            time.sleep(5 * (k + 1))
    return None


have_cell = {}
for m in meta:
    have_cell[(m["country"], m["subcategory"])] = have_cell.get((m["country"], m["subcategory"]), 0) + 1
stats = {"leak_dropped": 0, "dup_dropped": 0, "small_dropped": 0, "fetch_failed": 0}
sha_seen = {m["sha"] for m in meta}
ph_seen = np.zeros((200000, 64), dtype=bool); n_seen = 0
for m in meta:
    ph_seen[n_seen] = imagehash.hex_to_hash(m["phash"]).hash.flatten(); n_seen += 1
mf = open(f"{OUT}/meta.jsonl", "w")
for m in meta:
    mf.write(json.dumps(m, ensure_ascii=False) + "\n")

with ThreadPoolExecutor(3) as sx:
    for n, (cell, hits) in enumerate(sx.map(search_cell, cells)):
        c, d, cat, sub, _ = cell
        if time.time() - T0 > BUDGET_H * 3600:
            print("time budget reached, stopping", flush=True); break
        need = PER_CELL - have_cell.get((c, sub), 0)
        todo = []
        for h in hits:
            if h["title"] not in seen_titles:
                seen_titles.add(h["title"]); todo.append(h)
        todo = todo[: max(0, need * 2)]
        with ThreadPoolExecutor(12) as fx:
            blobs = list(fx.map(fetch, todo))
        kept = 0
        for h, b in zip(todo, blobs):
            if kept >= need:
                break
            if not b:
                stats["fetch_failed"] += 1; continue
            try:
                im = Image.open(io.BytesIO(b)).convert("RGB")
            except Exception:
                stats["fetch_failed"] += 1; continue
            if min(im.size) < 400:
                stats["small_dropped"] += 1; continue
            sha = hashlib.sha256(b).hexdigest()
            ph, dh = imagehash.phash(im), imagehash.dhash(im)
            leak = near_mmcqa(ph, dh)
            if leak:
                stats["leak_dropped"] += 1
                rej.write(json.dumps({"title": h["title"], "reason": "near_mmcqa_" + leak}) + "\n"); continue
            if sha in sha_seen or (n_seen and ((ph_seen[:n_seen] != ph.hash.flatten()).sum(1) <= 6).any()):
                stats["dup_dropped"] += 1; continue
            open(f"{IMG}/{sha}.jpg", "wb").write(b)
            m = {**{k: v for k, v in h.items() if k != "thumb"}, "sha": sha, "phash": str(ph), "w": im.size[0], "h": im.size[1]}
            mf.write(json.dumps(m, ensure_ascii=False) + "\n"); mf.flush()
            sha_seen.add(sha); ph_seen[n_seen] = ph.hash.flatten(); n_seen += 1; kept += 1
            have_cell[(c, sub)] = have_cell.get((c, sub), 0) + 1
        if n % 20 == 0 or SMOKE:
            tot = sum(have_cell.values())
            print(f"cell {n}/{len(cells)} {c} | {sub}: +{kept} | total {tot} | {stats} | {(time.time()-T0)/60:.0f} min", flush=True)
            json.dump(searched, open(f"{OUT}/searched.json", "w"))

json.dump(searched, open(f"{OUT}/searched.json", "w"))
stats["images"] = sum(have_cell.values()); stats["cells_with_images"] = len(have_cell); stats["minutes"] = round((time.time()-T0)/60, 1)
json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1)
print("DONE", stats, flush=True)
