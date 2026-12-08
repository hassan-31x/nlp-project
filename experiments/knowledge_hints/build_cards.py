"""KB v0 builder, step 1: named MENA cultural entities from Wikidata (SPARQL, few queries) that have an English Wikipedia article;
step 2: lead paragraphs from the MediaWiki API, serial and polite (the first parallel category crawler was rate limited, HTTP 429).
Output knowledge-base/cards.jsonl {qid, title, label, desc, classes, countries, text}; caches SPARQL/extract answers (resumable)."""
import json, re, sys, time
from pathlib import Path
import requests
HERE = Path(__file__).resolve().parent
UA = {"User-Agent": "mmcqa-research/1.0 (academic shared-task knowledge base; polite serial crawler)"}
COUNTRIES = {"Morocco": "Q1028", "Algeria": "Q262", "Tunisia": "Q948", "Libya": "Q1016", "Egypt": "Q79", "Sudan": "Q1049",
             "Mauritania": "Q1025", "Saudi Arabia": "Q851", "Yemen": "Q805", "Oman": "Q842", "UAE": "Q878", "Qatar": "Q846",
             "Bahrain": "Q398", "Kuwait": "Q817", "Iraq": "Q796", "Syria": "Q858", "Lebanon": "Q822", "Jordan": "Q810",
             "Palestine": "Q219060", "Palestinian territories": "Q23792", "Western Sahara": "Q6250"}
CLASSES = {"mosque": "Q32815", "castle": "Q23413", "fortress": "Q57831", "archaeological site": "Q839954",
           "tourist attraction": "Q570116", "museum": "Q33506", "palace": "Q16560", "tower": "Q12518", "bridge": "Q12280",
           "marketplace": "Q330284", "monument": "Q4989906", "church building": "Q16970", "mausoleum": "Q39614",
           "skyscraper": "Q11303", "dish": "Q746549", "garment": "Q11460", "musical instrument": "Q34379",
           "festival": "Q132241", "city": "Q515", "mountain range": "Q46831", "stadium": "Q483110", "airline": "Q46970",
           "flag": "Q14660", "ruins": "Q109607", "temple": "Q44539", "square": "Q174782", "mosque complex": "Q1128397",
           "historic district": "Q15661340", "island": "Q23442", "beach": "Q40080", "oasis": "Q43742", "cave": "Q35509",
           "national park": "Q46169", "dam": "Q12323", "lighthouse": "Q39715", "university": "Q3918", "sports event": "Q1656682"}
ORIGIN_CLASSES = {"dish": "Q746549", "garment": "Q11460", "musical instrument": "Q34379", "festival": "Q132241",
                  "food": "Q2095", "drink": "Q40050", "bread": "Q7802", "dessert": "Q182940", "headgear": "Q1050433",
                  "dance": "Q11639", "game": "Q11410", "handicraft": "Q11019", "textile": "Q28823"}
EP = "https://query.wikidata.org/sparql"
s = requests.Session(); s.headers.update(UA)

def sparql(q, tries=4):
    for k in range(tries):
        try:
            r = s.get(EP, params={"query": q, "format": "json"}, timeout=70)
            if r.status_code == 200:
                return r.json()["results"]["bindings"]
            print("  sparql", r.status_code, flush=True); time.sleep(5 * (k + 1))
        except requests.RequestException as e:
            print("  sparql err", type(e).__name__, flush=True); time.sleep(5 * (k + 1))
    return None

groups = [list(COUNTRIES.values())[i::3] for i in range(3)]
ents = {}
for name, qid in CLASSES.items():
    f = HERE / "cache" / f"sparql_{name.replace(' ','_')}.json"
    if f.exists():
        rows = json.loads(f.read_text())
    else:
        rows = []
        for g in groups:
            vals = " ".join("wd:" + q for q in g)
            got = None
            for path in ("wdt:P31/wdt:P279?", "wdt:P31"):
                q = f"""SELECT ?item ?itemLabel ?itemDescription ?title ?countryLabel WHERE {{
                  ?item {path} wd:{qid} . ?item wdt:P17 ?country . VALUES ?country {{ {vals} }}
                  ?sl schema:about ?item; schema:isPartOf <https://en.wikipedia.org/>; schema:name ?title .
                  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }} }} LIMIT 4000"""
                got = sparql(q, tries=2)
                if got is not None:
                    break
            rows += got or []
            time.sleep(2)
        f.write_text(json.dumps(rows))
    for r in rows:
        qid_ = r["item"]["value"].rsplit("/", 1)[1]
        e = ents.setdefault(qid_, {"qid": qid_, "title": r["title"]["value"], "label": r.get("itemLabel", {}).get("value", ""),
                                   "desc": r.get("itemDescription", {}).get("value", ""), "classes": [], "countries": []})
        if name not in e["classes"]: e["classes"].append(name)
        c = r.get("countryLabel", {}).get("value", "")
        if c and c not in e["countries"]: e["countries"].append(c)
    print(f"{name:20} {len(rows):5} rows, total entities {len(ents)}", flush=True)
for name, qid in ORIGIN_CLASSES.items():   # items whose country is given as "country of origin" (P495), not P17
    f = HERE / "cache" / f"sparql_origin_{name.replace(' ','_')}.json"
    if f.exists():
        rows = json.loads(f.read_text())
    else:
        rows = []
        for g in groups:
            vals = " ".join("wd:" + q for q in g)
            q = f"""SELECT ?item ?itemLabel ?itemDescription ?title ?countryLabel WHERE {{
              ?item wdt:P31/wdt:P279? wd:{qid} . ?item wdt:P495 ?country . VALUES ?country {{ {vals} }}
              ?sl schema:about ?item; schema:isPartOf <https://en.wikipedia.org/>; schema:name ?title .
              SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }} }} LIMIT 3000"""
            rows += sparql(q, tries=2) or []
            time.sleep(2)
        f.write_text(json.dumps(rows))
    for r in rows:
        qid_ = r["item"]["value"].rsplit("/", 1)[1]
        e = ents.setdefault(qid_, {"qid": qid_, "title": r["title"]["value"], "label": r.get("itemLabel", {}).get("value", ""),
                                   "desc": r.get("itemDescription", {}).get("value", ""), "classes": [], "countries": []})
        if name not in e["classes"]: e["classes"].append(name)
        c = r.get("countryLabel", {}).get("value", "")
        if c and c not in e["countries"]: e["countries"].append(c)
    print(f"origin {name:14} {len(rows):5} rows, total entities {len(ents)}", flush=True)
(HERE / "entities.json").write_text(json.dumps(list(ents.values()), ensure_ascii=False))

titles = sorted({e["title"] for e in ents.values()})
ex = {}
exf = HERE / "cache" / "extracts.json"
if exf.exists(): ex = json.loads(exf.read_text())
todo = [t for t in titles if t not in ex]
print("titles", len(titles), "to fetch", len(todo), flush=True)
API = "https://en.wikipedia.org/w/api.php"
for i in range(0, len(todo), 20):
    chunk = todo[i:i + 20]
    for k in range(6):
        r = s.get(API, params={"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": 20, "exchars": 650,
                               "redirects": 1, "titles": "|".join(chunk), "format": "json", "formatversion": 2, "maxlag": 5}, timeout=60)
        if r.status_code == 200 and "error" not in r.json():
            break
        time.sleep(5 * (k + 1))
    d = r.json().get("query", {})
    norm = {n["from"]: n["to"] for n in d.get("normalized", [])}; red = {n["from"]: n["to"] for n in d.get("redirects", [])}
    got = {p["title"]: (p.get("extract") or "").strip() for p in d.get("pages", [])}
    for t in chunk:
        ex[t] = got.get(red.get(norm.get(t, t), norm.get(t, t)), "")
    if (i // 20) % 20 == 0:
        exf.write_text(json.dumps(ex)); print(f"extracts {len(ex)}/{len(titles)}", flush=True)
    time.sleep(1.1)
exf.write_text(json.dumps(ex))
n = 0
with open(HERE / "cards.jsonl", "w") as f:
    for e in ents.values():
        e["text"] = ex.get(e["title"], "")
        if len(e["text"]) > 40:
            f.write(json.dumps(e, ensure_ascii=False) + "\n"); n += 1
print("cards written", n, flush=True)
