import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parent.parent
run = root / "work/seed-replication"
launcher = Path(sys.argv[1])
out = root / "outputs/seed_replication"
methods = {"canonical": "Canonical light", "mixed_raw": "Raw mixed lighting",
           "global": "Global correction", "global_local": "Global + local"}
colors = {"canonical": "#727883", "mixed_raw": "#9c4a29", "global": "#235997", "global_local": "#117766"}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


verification = json.loads((run / "verification.json").read_text())
assert verification["completed_reconstructions"] == 8
assert verification["heldout_rows_including_seed_0"] == 36
assert all(verification[x] for x in ("seed_0_primary_metrics_reproduced", "frozen_input_hashes_unchanged",
                                    "frozen_reference_hash_unchanged"))
manifest = json.loads((run / "run.json").read_text())
assert manifest["launcher_sha256"] == digest(launcher)
with (run / "by_seed.csv").open(newline="") as stream:
    rows = {(int(row["training_seed"]),row["arm"]):row for row in csv.DictReader(stream)}
assert set(rows) == {(seed,method) for seed in range(3) for method in methods}
with (run / "per_view.csv").open(newline="") as stream:
    views = list(csv.DictReader(stream))
assert len(views) == 36
assert {int(row["heldout_view"]) for row in views} == {12,19,28}
for seed in (1,2):
    for method in methods:
        model = run / f"seed_{seed}" / method
        record = json.loads((model / "evaluation/metrics.json").read_text())
        assert record["training_seed"] == seed
        assert record["frozen_reference_sha256"] == manifest["frozen_reference_sha256"]
        assert record["input_sha256"] == manifest["sha256_by_training_input"][method]
        assert record["checkpoint_sha256"] == digest(record["checkpoint"])
        assert f"Applied training RNG seed {seed}" in (model / "train.log").read_text(encoding="utf-8")

out.mkdir(parents=True, exist_ok=True)
for filename in ("by_seed.csv", "per_view.csv"):
    shutil.copy2(run / filename, out / filename)

fig = plt.figure(figsize=(11.6, 7.9), layout="none")
fig.subplots_adjust(left=.08, right=.97, bottom=.09, top=.84, wspace=.20, hspace=.38)
grid = fig.add_gridspec(2,4, height_ratios=(1.15,1.0))
fig.patch.set_facecolor("#fcfbfa")
fig.text(.08,.947,"Seed replication on DTU scan 1", fontsize=23, fontweight="bold", color="#182132")
fig.text(.08,.904,"12 training views · fixed inputs and references · three 3DGS seeds", fontsize=11, color="#475066")
ax = fig.add_subplot(grid[0,:2])
ax.set_title("Mean scan-depth error across three held-out cameras",loc="left", fontsize=10)
for method, label in methods.items():
    ax.plot(range(3),[float(rows[seed,method]["scan_mae_mm"]) for seed in range(3)],
            color=colors[method], linewidth=1.8, marker="o", markersize=5, label=label)
ax.set(xticks=range(3),xlabel="Training seed",ylabel="Scan-depth MAE (mm)")
ax.grid(axis="y", alpha=.22)
ax.legend(loc="upper right", frameon=False, fontsize=8)
second = fig.add_subplot(grid[0,2:])
second.set_title("Canonical-light error by held-out camera",loc="left", fontsize=10)
for view,color in [(12,"#a13b36"),(19,"#666d80"),(28,"#557e89")]:
    values = sorted((int(row["training_seed"]),float(row["scan_mae_mm"])) for row in views
                    if row["arm"] == "canonical" and int(row["heldout_view"]) == view)
    second.plot(*zip(*values),color=color,linewidth=1.8,marker="o", markersize=5,label=f"Camera {view}")
second.set(xticks=range(3), xlabel="Training seed")
second.grid(axis="y",alpha=.22)
second.legend(loc="upper right", frameon=False,fontsize=8)
fig.text(.08,.406,"Canonical-light reconstruction at camera 12",fontsize=11,fontweight="bold",color="#182132")
left=fig.add_subplot(grid[1,0]); left.axis("off")
with Image.open(root/"work/nested-pilot/scan1/references/heldout_012.png") as im:
    left.imshow(im)
left.set_title("Held-out photograph",fontsize=9)
near_fraction = {}
for seed in range(3):
    root_scene = run/"seed_0_recheck/canonical" if seed == 0 else run/f"seed_{seed}/canonical/evaluation"
    with np.load(root_scene/"geometry_012.npz") as data:
        error = 1000*(data["depth"]-data["scan"])
    valid = np.isfinite(error)
    near_fraction[seed] = float(np.mean(error[valid] < -50))
    pane = fig.add_subplot(grid[1,seed+1])
    field = pane.imshow(error,cmap=plt.get_cmap("RdBu_r").with_extremes(bad="#dadce1"),
                        norm=TwoSlopeNorm(vmin=-120,vcenter=0,vmax=120))
    pane.set_title(f"Seed {seed} · {float(rows[seed,'canonical']['view12_scan_mae_mm']):.1f} mm MAE",fontsize=9)
    pane.axis("off")
colorbar=fig.colorbar(field,cax=fig.add_axes([.55,.085,.34,.016]),orientation="horizontal",extend="both")
colorbar.set_label("Signed scan-depth error (mm)", labelpad=1,fontsize=9)
fig.text(.08,.085,"Gray pixels lack usable geometry reference.",fontsize=8,color="#475066")
fig.savefig(out/"seed_diagnostics.png",dpi=160)
plt.close(fig)

analyses = {"camera_12_canonical_fraction_more_than_50mm_early": near_fraction,
            "mean_camera_depth_error_is_unweighted_across_heldout_views": True}
(run/"diagnostic_summary.json").write_text(json.dumps(analyses,indent=2)+"\n")
paths = {"replicate_training_seeds.py": launcher}
for candidate in ("run.json","verification.json","diagnostic_summary.json","by_seed.csv","per_view.csv"):
    paths[candidate] = run/candidate
for seed_dir in run.glob("seed_*"):
    for file in seed_dir.rglob("*"):
        if file.is_file() and "model" not in file.relative_to(seed_dir).parts:
            paths[file.relative_to(run).as_posix()] = file
with ZipFile(out/"seed_evidence.zip","w",compression=ZIP_DEFLATED,compresslevel=2) as archive:
    for name,p in sorted(paths.items()):
        archive.write(p,name)
with ZipFile(out/"seed_evidence.zip") as archive:
    assert archive.testzip() is None
print("Verified and archived",len(paths),"files")
print(json.dumps(analyses,indent=2))
