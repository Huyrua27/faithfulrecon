"""Verify the committed comparison without downloading evidence or installing packages."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path


STUDY = Path(__file__).resolve().parents[1]
COMPARISON = Path("outputs/published_comparison")


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_file(path, expected, size=None):
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Unexpected size: {path}")
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def verify_study(study):
    out = study / COMPARISON
    manifest = read_json(out / "result_hashes.json")
    receipt = read_json(out / "chroma_extracted_replay.json")
    expected = receipt["freshly_regenerated"]
    if not receipt["all_equal"] or receipt["comparison_checkpoints"] != 72:
        raise ValueError("Incomplete historical scoring receipt")
    if len(manifest["files"]) != 13 or any(expected[k] != v for k, v in manifest["files"].items()):
        raise ValueError("The table digests differ between the two independent records")
    for name, digest in expected.items():
        if Path(name).name != name:
            raise ValueError(f"Unexpected comparison filename: {name}")
        verify_file(out / name, digest)
    verify_file(study / "scripts/published_chroma_score.py", manifest["scorer_sha256"])
    checker = read_json(out / "independent_check.json")
    verify_file(study / "scripts/published_chroma_check.py", checker["checker_sha256"])
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    args = parser.parse_args()
    expected = verify_study(args.study)
    print(f"Verified {len(expected)} comparison files, including all 13 tables, and both scoring scripts.")
