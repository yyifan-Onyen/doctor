"""Write provenance.json for a model directory downloaded from the Hugging Face Hub.

Usage:
  python hbench/scripts/provenance.py <model_dir> <repo_id> <revision> [--tree <hf_tree.json>]

Every regular file in <model_dir> (except the hub client's .cache/) is hashed with sha256. If an HF tree
listing (GET https://huggingface.co/api/models/<repo>/tree/<revision>?recursive=1) is given, the LFS
sha256 of each large file is compared with the local hash and the result is recorded. Standard library only.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("repo_id")
    ap.add_argument("revision")
    ap.add_argument("--tree", help="JSON file from the HF tree API at the same revision")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    files = sorted(
        os.path.relpath(os.path.join(dp, fn), args.model_dir)
        for dp, dns, fns in os.walk(args.model_dir)
        for fn in fns
        if not os.path.relpath(dp, args.model_dir).startswith(".cache") and fn != "provenance.json"
    )
    digests = {rel: sha256(os.path.join(args.model_dir, rel)) for rel in files}
    out = {
        "source": f"https://huggingface.co/{args.repo_id}",
        "repo_id": args.repo_id,
        "revision": args.revision,
        "downloaded_at": datetime.date.today().isoformat(),
        "sha256": digests,
    }
    if args.tree:
        tree = {t["path"]: t for t in json.load(open(args.tree))}
        checked, mismatched, missing = [], [], []
        for rel, digest in digests.items():
            entry = tree.get(rel)
            if entry is None:
                missing.append(rel)
                continue
            if entry.get("size") is not None and entry["size"] != os.path.getsize(os.path.join(args.model_dir, rel)):
                mismatched.append(rel)
            oid = (entry.get("lfs") or {}).get("oid")
            if oid:
                (checked if oid == digest else mismatched).append(rel)
        out["hub_check"] = {
            "lfs_sha256_matched": checked,
            "mismatched": mismatched,
            "not_in_tree": missing,
            "sizes_compared": "all files listed in the tree",
        }
        if mismatched:
            print("MISMATCH:", mismatched, file=sys.stderr)
    if args.note:
        out["note"] = args.note
    with open(os.path.join(args.model_dir, "provenance.json"), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in out.items() if k != "sha256"}, indent=1))
    return 1 if out.get("hub_check", {}).get("mismatched") else 0


if __name__ == "__main__":
    raise SystemExit(main())
