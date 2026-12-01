"""Build a self-contained Colab replay from the public-image scene and frozen checkpoints."""
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import textwrap
from zipfile import ZIP_DEFLATED, ZipFile


root, workspace = map(Path, sys.argv[1:])
out = root / "outputs/expanded_preprocessing/colab_replay.ipynb"
package = io.BytesIO()
with ZipFile(package, "w", ZIP_DEFLATED) as bundle:
    for name in ("tone_residual", "selective_model", "selective_data", "field_predictor"):
        bundle.write(workspace / f"scripts/{name}.py", f"scripts/{name}.py")
    for name in [
        "outputs/tone_residual/tone_residual.pt",
        "outputs/tone_residual/tone_no_color.pt",
        "outputs/selective_model/selective.pt",
        "work/selective-inputs/scan37/mixed/inputs.npz",
        "work/selective-inputs/scan37/mixed/provenance.json",
    ]:
        bundle.write(root / name, name)
    ref = root / "work/tone-exports/scan37"
    bundle.write(ref / "tone_nodes.npz", "expected/tone_nodes.npz")
    files = sorted((ref / "tone_residual/predicted").glob("*.png"))
    assert len(files) == 12
    for path in files:
        bundle.write(path, f"expected/primary/{path.name}")
data = package.getvalue()
sha = hashlib.sha256(data).hexdigest()

def cell(kind, contents, **meta):
    result = {"cell_type":kind,"metadata":meta,"source":contents.splitlines(True)}
    if kind == "code":
        result.update(outputs=[],execution_count=None)
    return result

definition = r'''
import hashlib, io, json, platform, subprocess, sys, tempfile, zipfile
from pathlib import Path
import base64
import numpy as np
from PIL import Image, __version__ as pillow_version
import torch

archive = base64.b64decode(payload)
assert hashlib.sha256(archive).hexdigest() == expected_sha
with tempfile.TemporaryDirectory(prefix="dtu37-") as tmp:
    root = Path(tmp)
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        for entry in bundle.namelist():
            assert not Path(entry).is_absolute() and ".." not in Path(entry).parts
        bundle.extractall(root)
    subprocess.run([sys.executable, str(root / "scripts/tone_residual.py"),
                    "export", str(root), "--scene", "37"], check=True)
    result_dir = root / "work/tone-exports/scan37"
    points = []
    for ref in sorted((root / "expected/primary").glob("*.png")):
        local = np.asarray(Image.open(ref).convert("RGB"))
        remote = np.asarray(Image.open(result_dir / "tone_residual/predicted" / ref.name).convert("RGB"))
        diff = np.abs(local.astype(np.int16) - remote.astype(np.int16))
        points.append((ref.name, int(diff.max()), int(np.count_nonzero(diff)), int(diff.size)))
    assert len(points) == 12
    with np.load(root / "expected/tone_nodes.npz") as old, np.load(result_dir / "tone_nodes.npz") as new:
        assert np.array_equal(old["ids"], new["ids"])
        node_error = float(np.max(np.abs(old["tone_residual"] - new["tone_residual"])))
    audit = json.loads((result_dir / "manifest.json").read_text())
    outcome = dict(scene=37, arm="tone_residual", views=len(points), total_channels=sum(p[3] for p in points),
        exact_images=sum(p[1] == 0 for p in points), changed_channels=sum(p[2] for p in points),
        max_uint8_error=max(p[1] for p in points), max_node_error=node_error,
        differing_views={p[0]:p[2] for p in points if p[2]}, export_checks=audit["checks"]["tone_residual"],
        bundle_sha256=expected_sha, input_sha256=audit["input_sha256"], python=sys.version.split()[0],
        machine=platform.machine(), os=platform.system(), torch=str(torch.__version__),
        pillow=pillow_version, numpy=np.__version__)
    print("DTU37_REPLAY " + json.dumps(outcome, sort_keys=True))
'''
book = json.loads(out.read_text(encoding="utf-8"))
book["cells"] = [
    cell("markdown", "# DTU scan 37 CPU inference replay\n\nRun all cells on a standard CPU. This replay applies the frozen input corrector to 12 mixed-light views, then compares every decoded RGB value and the predicted 5×5 fields to the Windows export. The embedded archive includes the inference inputs, frozen weights, source code and expected predictions. The reference predictions are opened for comparison only after the independent export finishes.\n"),
    cell("code", "#@title Load packaged scan 37 inputs and reference outputs\nexpected_sha = " + repr(sha) + "\npayload = '''\n" + "\n".join(textwrap.wrap(base64.b64encode(data).decode(), 4000)) + "\n'''\n",cellView="form"),
    cell("code", definition.strip()+"\n"),
]
book["metadata"].update(colab={"name":out.name}, kernelspec={"display_name":"Python 3","name":"python3","language":"python"})
out.write_text(json.dumps(book,ensure_ascii=False),encoding="utf-8")
print(f"{out.name}: {out.stat().st_size} bytes, bundle sha256 {sha}")
