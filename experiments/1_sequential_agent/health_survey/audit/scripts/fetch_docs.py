"""Download the public CDC documentation page (.htm codebook) of every downloaded XPT file (manifest), into
source/docs/<cycle>/<FILE>.htm, with a manifest (URL, sha256). Used for (1) where each questionnaire was administered
(MEC vs household, §16 O4) and (2) value labels / continuous ranges for the typing dictionary (scripts/parse_docs.py).
Public pages, generic user agent. Restartable. usage: python -I -B scripts/fetch_docs.py   (from experiments/1_sequential_agent/health_survey/audit)"""
import hashlib
import json
import os
import time
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (research-client)"}
man = [json.loads(x) for x in open("data/raw/manifest.jsonl")]
os.makedirs("source/docs", exist_ok=True)
out_man = "source/docs/manifest.jsonl"
done = {json.loads(x)["url"] for x in open(out_man)} if os.path.exists(out_man) else set()
n_ok = n_bad = 0
with open(out_man, "a") as f:
    for m in man:
        url = m["url"].rsplit(".", 1)[0] + ".htm"
        if url in done:
            continue
        path = f"source/docs/{m['cycle']}/{m['file'].rsplit('.', 1)[0].upper()}.htm"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = None
        for k in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                    data = r.read()
                break
            except Exception as e:  # noqa: BLE001
                time.sleep(3 * (k + 1))
                last = type(e).__name__
        if not data or b"Variable Name" not in data and b"VARIABLE NAME" not in data.upper():
            n_bad += 1
            print("no codebook:", m["cycle"], m["file"], len(data or b""))
            continue
        open(path, "wb").write(data)
        f.write(json.dumps({"cycle": m["cycle"], "file": m["file"], "stem": m["stem"], "url": url, "path": path,
                            "sha256": hashlib.sha256(data).hexdigest()}) + "\n")
        f.flush()
        n_ok += 1
        time.sleep(0.2)
print("docs fetched", n_ok, "missing", n_bad)
