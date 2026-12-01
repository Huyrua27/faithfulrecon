"""Compare matched-pair accuracy and coverage on fixed DTU development pairs."""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from data import DTU, perturb, perturbation, select_light
from geometry import scan_depth, summary
from matching import FrozenMatcher, verify
from pilot import graph, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("pilot.json"))
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    # Fixed moderate-baseline training pairs. No held-out test scene tuning.
    pairs = [(8, 18), (13, 27)]
    views = sorted({i for pair in pairs for i in pair})
    anchor, light = cfg["anchor"], cfg["canonical_light"]
    sources = {}
    for s in cfg["scenes"]:
        dataset = DTU(args.data, s, cfg["width"])
        canonical, cams = {}, {}
        for i in views:
            canonical[i], cams[i] = dataset.image(i, light)
        pts, obs = dataset.points(), dataset.observation_mask()
        depths = {i: scan_depth(cams[i], pts, obs) for i in views}
        del pts, obs
        cases = {}
        for case in cfg["schedule"]:
            inputs = {}
            for i in views:
                choice = select_light(i, anchor, light, case, cfg["mixed_lighting"])
                raw = canonical[i] if choice == light else dataset.image(i, choice)[0]
                ev, wb = perturbation(cfg["seed"], s, i, anchor, case, cfg["max_exposure_stops"],
                                      cfg["max_white_balance_log"])
                inputs[i] = perturb(raw, ev, wb)[0]
            cases[case] = inputs
        sources[s] = (canonical, cams, depths, cases, dataset.sources)
    import torch
    torch.manual_seed(cfg["seed"])
    for name in ("romav2", "romatch"):
        start = perf_counter()
        matcher = FrozenMatcher(name, args.weights)
        init = perf_counter() - start
        print(name, flush=True)
        results = {"matcher": matcher.metadata, "init_seconds": init, "cross_view_pairs": pairs, "scenes": {}}
        cache = args.output / "native_cache"
        for s, (canonical, cams, depths, cases, checksums) in sources.items():
            results["scenes"][s] = {"source_hashes": checksums, "cases": {}}
            for case, inputs in cases.items():
                _, diag = graph(cams, inputs, matcher, cache, cfg, pair_ids=pairs, scan=depths)
                view = views[0]
                start = perf_counter()
                fields, key = matcher.pair(canonical[view], inputs[view], cache)
                cam = cams[view]
                _, known = verify(view, view, cam, cam, fields, cfg["stride"], cfg["confidence_min"],
                                  cfg["fb_limit_px"], cfg["epipolar_limit_px"])
                epe = np.linalg.norm(known["target"] - known["uv"], axis=1)
                diag["same_pose"] = {"view": view, "cache_key": key,
                    "seconds_including_cache_io": perf_counter()-start, "accuracy_coverage": [
                        {"confidence_min": threshold, "coverage": float(mask.mean()), "epe_px": summary(epe[mask])}
                        for threshold in cfg["matcher_curves"] for mask in
                        [known["valid"] & (known["conf"] >= threshold)]]}
                results["scenes"][s]["cases"][case] = diag
                print(f"  scan{s} {case}", flush=True)
        write_json(args.output / f"{name}.json", results)
        del matcher
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
