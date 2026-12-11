"""Download training photos from iNaturalist (research-grade, openly licensed).

For every species in regions/<region>.json:
  - find the iNaturalist taxon
  - collect photos, Philippines first, then worldwide, up to PER_CLASS
Also builds an "__other__" class from other plants (and some animals) seen in the
Philippines, so the model can say "this isn't one of mine".

Output: data/<class_index>/<photo_id>.jpg and data/classes.json
"""
import json, os, sys, time, pathlib, random
from concurrent.futures import ThreadPoolExecutor
import requests

REGION = os.environ.get("REGION", "cebu")
PER_CLASS = int(os.environ.get("PER_CLASS", "220"))
OTHER = int(os.environ.get("OTHER", "900"))
LICENSES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa,cc-by-nd,cc-by-nc-nd"
API = "https://api.inaturalist.org/v1"
ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "data"
S = requests.Session()
S.headers["User-Agent"] = "Wildlens-trainer/1.0 (github.com/rentschlerm/wildlens)"

def api(path, **params):
    for attempt in range(6):
        try:
            r = S.get(f"{API}/{path}", params=params, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(5 * (attempt + 1)); continue
            r.raise_for_status()
            time.sleep(1.0)  # iNaturalist asks for ~1 request/second
            return r.json()
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"API failed: {path} {params}")

def norm(s):
    return " ".join(s.replace("×", " ").replace(" x ", " ").lower().split())

def find_taxon(name):
    res = api("taxa", q=name.replace("×", "").replace("  ", " "), is_active="true", per_page=10)["results"]
    want = norm(name)
    for t in res:
        if norm(t["name"]) == want:
            return t
    for t in res:  # synonym match: iNat returns the accepted taxon for an old name
        if t.get("matched_term") and norm(t["matched_term"]) == want and t["rank"] in ("species", "hybrid", "variety", "subspecies"):
            return t
    for t in res:
        if t["rank"] in ("species", "hybrid") and norm(t["name"]).split()[0] == want.split()[0]:
            return t
    return None

def photos_for(params, limit, seen):
    out, page = [], 1
    while len(out) < limit and page <= 10:
        j = api("observations", quality_grade="research", photos="true", photo_license=LICENSES,
                per_page=200, page=page, order_by="votes", **params)
        for o in j["results"]:
            for ph in o.get("photos", [])[:2]:
                if ph["id"] in seen:
                    continue
                seen.add(ph["id"])
                out.append((ph["id"], ph["url"].replace("/square.", "/medium.")))
                if len(out) >= limit:
                    break
            if len(out) >= limit:
                break
        if len(j["results"]) < 200:
            break
        page += 1
    return out

def download(job):
    cls, pid, url = job
    dest = OUT / str(cls) / f"{pid}.jpg"
    if dest.exists():
        return True
    for attempt in range(3):
        try:
            r = S.get(url, timeout=60)
            if r.status_code == 200 and len(r.content) > 2000:
                dest.write_bytes(r.content)
                return True
        except requests.RequestException:
            pass
        time.sleep(2)
    return False

def main():
    region = json.loads((ROOT / "regions" / f"{REGION}.json").read_text(encoding="utf-8"))
    ph = api("places/autocomplete", q="Philippines")["results"]
    ph_id = next((p["id"] for p in ph if p.get("admin_level") == 0), ph[0]["id"])
    print("Philippines place_id", ph_id, flush=True)

    classes, jobs, seen, taxon_ids = [], [], set(), set()
    for sp in region["species"]:
        t = find_taxon(sp["s"])
        if not t:
            print(f"!! no taxon for {sp['s']}", flush=True)
            continue
        taxon_ids.add(t["id"])
        pics = photos_for({"taxon_id": t["id"], "place_id": ph_id}, PER_CLASS, seen)
        if len(pics) < PER_CLASS:
            pics += photos_for({"taxon_id": t["id"]}, PER_CLASS - len(pics), seen)
        print(f"{sp['s']:<34} -> {t['name']:<34} {len(pics)} photos", flush=True)
        if len(pics) < 25:
            print(f"!! too few photos for {sp['s']}, skipped", flush=True)
            continue
        idx = len(classes)
        classes.append({"s": sp["s"], "inat": t["name"], "taxon": t["id"], "n": len(pics)})
        (OUT / str(idx)).mkdir(parents=True, exist_ok=True)
        jobs += [(idx, pid, url) for pid, url in pics]

    # "__other__": plants and animals from the Philippines that are not in the list
    idx = len(classes)
    (OUT / str(idx)).mkdir(parents=True, exist_ok=True)
    other, page = [], 1
    while len(other) < OTHER and page <= 40:
        j = api("observations", quality_grade="research", photos="true", photo_license=LICENSES,
                place_id=ph_id, iconic_taxa="Plantae", per_page=200, page=page, order_by="random")
        for o in j["results"]:
            tx = o.get("taxon") or {}
            anc = set(tx.get("ancestor_ids") or []) | {tx.get("id")}
            if anc & taxon_ids or not o.get("photos"):
                continue
            p0 = o["photos"][0]
            if p0["id"] not in seen:
                seen.add(p0["id"]); other.append((p0["id"], p0["url"].replace("/square.", "/medium.")))
        page += 1
    j = api("observations", quality_grade="research", photos="true", photo_license=LICENSES,
            place_id=ph_id, iconic_taxa="Animalia,Fungi", per_page=200, order_by="random")
    for o in j["results"]:
        p0 = o["photos"][0]
        if p0["id"] not in seen:
            seen.add(p0["id"]); other.append((p0["id"], p0["url"].replace("/square.", "/medium.")))
    classes.append({"s": "__other__", "inat": "", "taxon": 0, "n": len(other)})
    jobs += [(idx, pid, url) for pid, url in other]
    print(f"__other__: {len(other)} photos", flush=True)

    print(f"Downloading {len(jobs)} photos for {len(classes)} classes...", flush=True)
    random.shuffle(jobs)
    ok = 0
    with ThreadPoolExecutor(16) as ex:
        for i, r in enumerate(ex.map(download, jobs)):
            ok += r
            if i % 2000 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    print(f"Downloaded {ok}/{len(jobs)}", flush=True)
    for i, c in enumerate(classes):
        c["n"] = len(list((OUT / str(i)).glob("*.jpg")))
    (OUT / "classes.json").write_text(json.dumps({"region": REGION, "classes": classes}, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
