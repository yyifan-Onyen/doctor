"""Verify published benchmark files and optionally unpack them into a fresh experiment root."""

import argparse
import gzip
import hashlib
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def entries():
    for line in (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        path = HERE / name
        if path.resolve() != path or not path.is_relative_to(HERE) or ".." in path.parts:
            raise ValueError(f"Invalid data path: {name}")
        yield path, checksum


def destination(src):
    name = src.relative_to(HERE)
    if name.parts[0] == "maque":
        return Path("downloads/MAQuE/data/profiles") / name.name
    if name.parts[0] == "doctor-grounded":
        name = Path("grounded-qwen3-4b") / name.name
    if name.suffix == ".gz":
        name = name.with_suffix("")
    return Path("data") / name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Create a new directory with the original input layout.")
    output = parser.parse_args().output
    files = list(entries())
    for path, checksum in files:
        with path.open("rb") as raw:
            if hashlib.file_digest(raw, "sha256").hexdigest() != checksum:
                raise ValueError(f"Checksum mismatch: {path.name}")
    print(f"Verified {len(files)} benchmark files.")
    if output is None:
        return
    if output.exists() or output.is_symlink():
        parser.error("Choose a new output directory to preserve any existing data.")
    output.mkdir(parents=True)
    for src, _ in files:
        target = output / destination(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        reader = gzip.open if src.suffix == ".gz" else open
        with reader(src, "rb") as stream, target.open("xb") as dst:
            shutil.copyfileobj(stream, dst)
    print(f"Unpacked benchmark files under {output.resolve()}")


if __name__ == "__main__":
    main()
