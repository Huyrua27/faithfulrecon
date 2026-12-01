"""Fetch release assets, checking their public SHA-256 values before using them."""
import argparse
from pathlib import Path, PurePosixPath
import os
import re
import shutil
import tempfile
from urllib.parse import quote
from urllib.request import Request, urlopen

from verify_study import STUDY, read_json, verify_file


RELEASE = "https://github.com/Huyrua27/faithfulrecon/releases/download/photometric-harmonization-v1"
DEFAULT_CACHE = STUDY / "work/public-evidence"
COMPARISON_PATHS = (
    "outputs/shadow_cap/shadow_cap_evidence.zip",
    "outputs/gc_benchmark/gc_benchmark_delta.zip",
    "outputs/published_comparison/chroma_reconstructions.zip",
)


def load_assets(manifest):
    release = read_json(manifest)
    records = list(release["assets"])
    for extra in release.get("additional_assets", []):
        records.append(dict(extra, study_path=extra["name"]))
    names, paths = set(), set()
    for record in records:
        name, relative = record["name"], record["study_path"]
        if not re.fullmatch(r"[a-zA-Z0-9._-]+", name) or name in {".", ".."}:
            raise ValueError(f"Invalid release asset name: {name!r}")
        parts = PurePosixPath(relative)
        if parts.is_absolute() or ".." in parts.parts or "\\" in relative or ":" in relative:
            raise ValueError(f"Invalid relative study path: {relative!r}")
        if not re.fullmatch(r"[a-f0-9]{64}", record["sha256"]) or int(record["size"]) <= 0:
            raise ValueError(f"Invalid digest or size: {name}")
        if name in names or relative in paths:
            raise ValueError(f"Duplicate asset: {name}")
        names.add(name)
        paths.add(relative)
    return records


def comparison_assets(records):
    by_path = {a["study_path"]: a for a in records}
    return [by_path[p] for p in COMPARISON_PATHS]


def fetch(record, cache, source_dir=None):
    cache.mkdir(parents=True, exist_ok=True)
    name = record["name"]
    target = cache / name
    if target.exists():
        verify_file(target, record["sha256"], record["size"])
        return target
    if source_dir:
        source = source_dir / name
        verify_file(source, record["sha256"], record["size"])
        if source.resolve() != target.resolve():
            try:
                os.link(source, target)
                return target
            except OSError:
                pass
    with tempfile.NamedTemporaryFile(dir=cache, prefix=name + ".", suffix=".part", delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        if source_dir:
            shutil.copyfile(source, partial)
        else:
            request = Request(RELEASE + "/" + quote(name), headers={"User-Agent": "faithfulrecon-study"})
            with urlopen(request, timeout=120) as incoming, partial.open("wb") as outgoing:
                shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
        verify_file(partial, record["sha256"], record["size"])
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=STUDY / "assets-manifest.json")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--source-dir", type=Path, help="An existing directory of release assets for offline use")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--all", action="store_true", help="Fetch every archive, including historical stages")
    choice.add_argument("--asset", action="append", help="Fetch only these exact release asset names (repeatable)")
    choice.add_argument("--list", action="store_true", help="List release names and sizes without downloading")
    args = parser.parse_args()
    records = load_assets(args.manifest)
    if args.list:
        for record in records:
            print(f"{record['size']:>12,}  {record['name']}  {record['study_path']}")
        return
    if args.asset:
        lookup = {r["name"]: r for r in records}
        if missing := set(args.asset) - lookup.keys():
            parser.error("Unknown release asset(s): " + ", ".join(sorted(missing)))
        selected = [lookup[n] for n in dict.fromkeys(args.asset)]
    else:
        selected = records if args.all else comparison_assets(records)
    for record in selected:
        print(f"Verifying {record['name']} ({record['size']:,} bytes)", flush=True)
        print(fetch(record, args.cache, args.source_dir), flush=True)


if __name__ == "__main__":
    main()
