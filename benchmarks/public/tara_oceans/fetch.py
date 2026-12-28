from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

RECORD = "https://zenodo.org/records/24029786/files"
FILES = {
    "miTAG.taxonomic.profiles.release.tsv.gz": (
        "6e6a154b46130d82b68fdf33718e978cde1d8bd0ff9f2dd9eeeefc1f694af833"
    ),
    "OM.CompanionTables.xlsx": "a8db75cda0a7acd21a5991858e63777fe4e8ee278c861677da1adf256b1ece3c",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    unexpected = sorted(p.name for p in dest.iterdir() if p.name not in FILES)
    if unexpected:
        sys.exit(f"{dest} holds unexpected files ({', '.join(unexpected)}); use an empty folder.")
    for name, expected in FILES.items():
        target = dest / name
        if target.exists() and sha256(target) == expected:
            print(f"ok (already here)  {name}")
            continue
        partial = target.with_suffix(target.suffix + ".part")
        request = urllib.request.Request(
            f"{RECORD}/{name}?download=1", headers={"User-Agent": "microtriad-fetch"}
        )
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        got = sha256(partial)
        if got != expected:
            partial.unlink()
            sys.exit(f"checksum mismatch for {name}: expected {expected}, got {got}")
        partial.replace(target)
        print(f"ok (downloaded)    {name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the Tara Oceans tables from Zenodo and check their SHA-256 hashes."
    )
    parser.add_argument("dest", type=Path, help="folder for the raw files (empty or verified)")
    fetch(parser.parse_args().dest)


if __name__ == "__main__":
    main()
