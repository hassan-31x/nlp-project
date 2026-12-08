"""S5: parse OpenRouter generations, filter to MMCQA-like open-ended QA. Usage: filter_s5.py <gen.jsonl> <out.jsonl>"""
import json, re, sys, collections, statistics as st
HEDGE = re.compile(r"\b(appears? to|seems? to|might be|could be|possibly|likely|cannot be determined|not clear|unclear|not visible|can't tell)\b", re.I)
rows = [json.loads(l) for l in open(sys.argv[1])]
stat = collections.Counter(); out = []; seen = set()
for r in rows:
    m = re.search(r"\{.*\}", r["raw"], re.S)
    try: d = json.loads(m.group(0))
    except Exception: stat["unparsed"] += 1; continue
    if d.get("image_category") != "Photograph" or not d.get("suitable"): stat["unsuitable"] += 1; continue
    for q in d.get("qa", []):
        a, qq = q.get("answer", "").strip(), q.get("question", "").strip()
        n = len(a.split()); nq = len(qq.split())
        if not (12 <= n <= 40): stat["len_a"] += 1; continue
        if not (7 <= nq <= 25): stat["len_q"] += 1; continue
        if HEDGE.search(a): stat["hedge"] += 1; continue
        if qq.lower() in seen: stat["dupq"] += 1; continue
        seen.add(qq.lower())
        out.append({"id": f"syn_{r['key'][:12]}_{len(out)}", "sha": r["key"], "question": qq, "answer": a, "country": r["meta"].get("country"), "subcategory": r["meta"].get("subcategory"), "cognitive": q.get("cognitive_focus")})
        stat["kept"] += 1
open(sys.argv[2], "w").write("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out))
print(dict(stat), "images", len({o["sha"] for o in out}))
if out:
    print("ans words", round(st.mean(len(o["answer"].split()) for o in out), 1), "q words", round(st.mean(len(o["question"].split()) for o in out), 1))
print(collections.Counter(o["country"] for o in out).most_common(18))
