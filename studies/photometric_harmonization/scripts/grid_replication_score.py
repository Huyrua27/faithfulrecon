"""Verify the frozen experiment and summarize discovery, replication and pooled seed effects."""

import argparse
from io import BytesIO
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
from grid_replication import ARMS, SEEDS, MATCHED, verify_inputs
from replicate_training_seeds import read_json, sha256, write_json
from rescore_teammate import support
from summarize_gate import compare
from target_grid_score import audit_models

CONTRASTS = (("oracle_10", "mixed_raw"), ("oracle_10", "oracle_5"), ("oracle_5", "mixed_raw"))
METRICS = ["mae_mm", "opacity20", "coverage", "bias_mm"]
KEYS = ["scene", "region", "arm", "seed"]


def discovery(root):
    """Read prior scores from the exact release that motivated this replication."""
    package = root / "outputs/target_grid/reproduction.zip"
    assert sha256(package) == read_json(package.with_name("release.json"))[package.name]["sha256"]
    with zipfile.ZipFile(package) as z:
        seeds = pd.read_csv(BytesIO(z.read("outputs/target_grid/by_seed.csv")))
        for s in (63, 83):
            name = f"work/extension-runs-{s}/manifest.json"
            assert z.read(name) == (root / name).read_bytes()
        assert (
            z.read("outputs/target_grid/geometry_audit.json")
            == package.with_name("geometry_audit.json").read_bytes()
        )
    seeds = seeds[seeds.arm.isin(ARMS)][KEYS + METRICS]
    assert len(seeds) == 54 and set(seeds.seed) == {0, 1, 2}
    return seeds


def fresh_scene(root, scene):
    w = root / "work"
    out = root / "outputs/grid_replication"
    run = w / f"grid-replication-runs-{scene}"
    _, hashes, original = verify_inputs(root, scene)
    frozen = read_json(out / f"inputs_{scene}.json")
    manifest = read_json(run / "manifest.json")
    assert frozen["protocol_sha256"] == sha256(out / "protocol.md")
    assert frozen["input_hashes"] == hashes == manifest["input_hashes"]
    assert frozen["source_sha256"] == sha256(Path(__file__).with_name("grid_replication.py"))
    assert manifest["seeds"] == list(SEEDS) and manifest["steps"] == [6000]
    for key in MATCHED:
        assert manifest[key] == original[key], key
    assert read_json(run / "complete.json") == dict(
        runs=9, evaluations=9, inputs_and_reference_verified=True
    )
    _, masks, registration = support(root, scene)
    previous = read_json(root / "outputs/target_grid/geometry_audit.json")[str(scene)]["registration"]
    assert (
        registration["scan_reference_sha256"]
        == manifest["fixed_reference_sha256"]
        == previous["scan_reference_sha256"]
    )
    for v in masks:
        assert registration["views"][v]["mask_sha256"] == previous["views"][str(v)]["mask_sha256"]
    views, models, evidence = [], [], {}
    for arm in ARMS:
        rows, checkpoints, checks = audit_models(run, scene, arm, SEEDS, masks)
        for seed in SEEDS:
            folder = run / f"seed_{seed}" / arm
            cmd = read_json(folder / "training.json")["command"]
            assert cmd[cmd.index("--iterations") + 1] == "6000"
            assert cmd[cmd.index("_train") + 1] == str(seed)
            assert cmd[cmd.index("-s") + 1] == manifest["inputs"][arm]
            assert f"Applied training RNG seed {seed} " in (folder / "train.log").read_text(
                encoding="utf-8"
            )
        views.extend(rows)
        models.extend(checkpoints)
        evidence.update(checks)
    return (
        views,
        models,
        dict(
            manifest_sha256=sha256(run / "manifest.json"),
            reference_sha256=registration["scan_reference_sha256"],
            mask_hashes={v: registration["views"][v]["mask_sha256"] for v in masks},
            checkpoints=evidence,
        ),
    )


def paired_tables(seeds):
    summaries, diffs = [], []
    for (scene, region), group in seeds.groupby(["scene", "region"]):
        for arm, ref in CONTRASTS:
            candidate = group[group.arm == arm].set_index("seed").sort_index()
            reference = group[group.arm == ref].set_index("seed").sort_index()
            assert candidate.index.tolist() == reference.index.tolist() == list(range(6))
            changes = pd.DataFrame(
                dict(
                    depth_gain_mm=reference.mae_mm - candidate.mae_mm,
                    opacity20_delta=candidate.opacity20 - reference.opacity20,
                    coverage_delta_pp=100 * (candidate.coverage - reference.coverage),
                )
            )
            identity = dict(scene=scene, region=region, candidate=arm, reference=ref)
            for seed, row in changes.iterrows():
                diffs.append(
                    dict(**identity, seed=seed, cohort="fresh" if seed in SEEDS else "discovery", **row)
                )
            for cohort, ids in (
                ("discovery", [0, 1, 2]),
                ("fresh", list(SEEDS)),
                ("pooled", list(range(6))),
            ):
                d = changes.loc[ids]
                result = dict(
                    **identity,
                    cohort=cohort,
                    n=len(d),
                    depth_gain_mm=d.depth_gain_mm.mean(),
                    depth_median_mm=d.depth_gain_mm.median(),
                    positive_seeds=int((d.depth_gain_mm > 0).sum()),
                    negative_seeds=int((d.depth_gain_mm < 0).sum()),
                    min_gain_mm=d.depth_gain_mm.min(),
                    max_gain_mm=d.depth_gain_mm.max(),
                    opacity20_delta=d.opacity20_delta.mean(),
                    opacity_excess_seeds=int((d.opacity20_delta > 0.005).sum()),
                    coverage_delta_pp=d.coverage_delta_pp.mean(),
                    meets_rule=None,
                )
                if cohort != "pooled":
                    baseline = compare(
                        group[group.seed.isin(ids)].assign(step=6000).to_dict("records"),
                        arm,
                        ref,
                        scene,
                    )
                    assert np.isclose(result["depth_gain_mm"], baseline["depth_gain_mm"])
                    assert np.isclose(result["opacity20_delta"], baseline["opacity20_delta"])
                    assert result["positive_seeds"] == baseline["positive_depth_seeds"]
                    result["meets_rule"] = baseline["meets_rule"]
                summaries.append(result)
    return pd.DataFrame(summaries), pd.DataFrame(diffs)


def score(root):
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    out = root / "outputs/grid_replication"
    old = discovery(root)
    views, models, audit = [], [], {}
    for scene in (63, 83):
        v, m, a = fresh_scene(root, scene)
        views.extend(v)
        models.extend(m)
        audit[str(scene)] = a
    df = pd.DataFrame(views)
    assert len(df) == 162 and len(models) == 18
    assert not df.duplicated(["scene", "region", "seed", "arm", "view"]).any()
    df.to_csv(out / "fresh_by_camera.csv", index=False)
    pd.DataFrame(models).to_csv(out / "fresh_checkpoints.csv", index=False)
    fresh = df.groupby(KEYS)[METRICS].mean().reset_index()
    seeds = pd.concat([old, fresh], ignore_index=True)
    assert len(seeds) == 108 and not seeds.duplicated(KEYS).any()
    seeds.to_csv(out / "all_seeds.csv", index=False)
    summaries, diffs = paired_tables(seeds)
    # The discovery reduction should reproduce the released gate, including the failed cell.
    with zipfile.ZipFile(root / "outputs/target_grid/reproduction.zip") as z:
        archived = pd.read_csv(BytesIO(z.read("outputs/target_grid/comparisons.csv")))
    match_keys = ["scene", "region", "candidate", "reference"]
    old_rows = summaries[summaries.cohort == "discovery"].merge(
        archived, on=match_keys, suffixes=("_replay", "_archive"), validate="one_to_one"
    )
    assert len(old_rows) == 18
    for metric in ("depth_gain_mm", "opacity20_delta", "coverage_delta_pp"):
        np.testing.assert_allclose(
            old_rows[metric + "_replay"], old_rows[metric + "_archive"], atol=1e-10, rtol=0
        )
    assert (old_rows.meets_rule_replay == old_rows.meets_rule_archive).all()
    summaries.to_csv(out / "contrasts.csv", index=False)
    diffs.to_csv(out / "paired_differences.csv", index=False)
    primary = summaries.query("candidate=='oracle_10' and region!='remaining' and cohort=='fresh'")
    assert len(primary) == 8
    counts = {ref: int(d.meets_rule.sum()) for ref, d in primary.groupby("reference")}
    write_json(
        out / "decision.json",
        dict(
            seeds=list(SEEDS),
            passes_of_four=counts,
            eligible_to_test_larger_head=all(n == 4 for n in counts.values()),
            fresh=primary.to_dict("records"),
        ),
    )
    write_json(out / "audit.json", audit)
    print(
        primary[
            [
                "reference",
                "scene",
                "region",
                "depth_gain_mm",
                "positive_seeds",
                "opacity20_delta",
                "meets_rule",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    score(p.parse_args().root.resolve())
