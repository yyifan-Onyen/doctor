"""Recheck every BibTeX field against the saved publisher or archive response."""

import difflib
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs/paper/revisit"
RAID = Path(os.environ["DRSI_ROOT"])
CACHE = RAID / "downloads/rev27/bib"
REPORT = RAID / "runs/rev27/publisher-check.json"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def export(key, url):
    """Apply only the documented source extraction and TeX changes."""
    name = url.rsplit("/", 1)[1]
    if not name.endswith(".bib"):
        name += ".bib"
    name = {
        "zheng2024large": "iclr2024zheng.raw",
        "zhao2021calibrate": "zhao21c.html",
        "deshpande2013approximation": "sbfe-cross.bib",
        "rivest1987learning": "rivest-cross.bib",
        "read2021classifier": "chains-cross.bib",
        "hirsh2004version": "hirsh-cross.bib",
        "genest1984pooling": "genest-cross.bib",
        "dembczynski2012on": "regret-label-cross.bib",
        "wang2019gaining": "wang19a.html",
    }.get(key, name)
    raw = (CACHE / name).read_bytes()
    src = raw.decode()
    if key in ("rivest1987learning","hirsh2004version"):
        src = src.replace("–", "--").replace("month=July", "month=jul")
    elif key == "deshpande2013approximation":
        src = src.replace("–", "--").replace("month=Dec", "month=dec")
    elif key == "demirovic2022murtree":
        src = src.replace("ć", r"{\'c}").replace("MurTree", "{MurTree}")
    elif key == "read2021classifier":
        src = src.replace("–", "--").replace("month=Feb", "month=feb")
    elif key == "genest1984pooling":
        src = src.replace("–", "--").replace("month=June", "month=jun")
    elif key == "dembczynski2012on":
        src = src.replace("–", "--").replace("month=June", "month=jun").replace("ń", r"{\'n}")
    elif key in ("zhao2021calibrate","wang2019gaining"):
        src = src[src.index("@InProceedings") :].split("\n}", 1)[0]
        src = src.split("\n  abstract", 1)[0] + "\n}"
    elif key == "isik2026names":
        src = src.replace("İ", r"{\.{I}}").replace("ş", r"{\c{s}}").replace("ı", r"{\i}")
    elif key == "trivedi2022musique":
        src = src.replace("♫ ", "")
    return src, name, digest(raw)


def entry(src):
    record = re.fullmatch(r"\s*@(\w+)\s*\{\s*([^,]+),(.+)\}\s*", src, re.S)
    if not record:
        raise ValueError((src[:42], src[-42:]))
    kind, key, fields = record.groups()
    return key.strip(), kind.lower() + " " + " ".join(fields.split())


def main():
    body = (PAPER / "refs.bib").read_text()
    results = {}
    parts = body.split("% BibTeX source: ")[1:]
    for block in parts:
        uri, rest = block.split("\n", 1)
        uri = uri.split()[0]
        local = rest.partition("\n%")[0].strip()
        key, fields = entry(local)
        if key in results:
            raise ValueError(key)
        fetched, name, sha = export(key, uri)
        _, official = entry(fetched)
        if fields != official:
            print(key)
            print("\n".join(difflib.unified_diff(official.split(), fields.split(), n=1))[:530])
            raise ValueError(f"Unexpected BibTeX change for {key}")
        results[key] = dict(url=uri, file=name, source=sha, fields=digest(fields.encode()))
    if not results or len(results) != len(re.findall(r"(?m)^@\w+\s*\{", body)):
        raise ValueError("Missing BibTeX source")
    record = dict(refs=digest(body.encode()), document=results)
    REPORT.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    print(f"{len(results)} entries matched | report {digest(REPORT.read_bytes())}")


if __name__ == "__main__":
    main()
