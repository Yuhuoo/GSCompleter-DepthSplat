"""Recompute DL3DV Appendix Table III, pairing by scene and original target."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import scipy

from analyze_paired_scene_metrics import (
    METRICS, compute_metrics, load_rgb, summarize, target_images, write_csv,
)

# Transcribed from Table III. Used only for checking the rounded report.
COLUMNS = ("baseline", "baseline_sd", "ours", "ours_sd", "gain", "low", "high", "win", "p_H")
REFERENCE = {
    "DepthSplat": {
        "psnr": "21.49 4.12 22.45 3.76 +0.96 0.74 1.23 77.9% 1.14e-13",
        "ssim": "0.748 0.148 0.750 0.149 +0.002 0.000 0.003 52.1% 0.455",
        "lpips": "0.185 0.096 0.182 0.094 +0.003 0.001 0.004 51.4% 0.138",
    },
    "VolSplat": {
        "psnr": "17.96 3.30 20.02 2.68 +2.06 1.78 2.36 97.1% 5.82e-23",
        "ssim": "0.672 0.144 0.671 0.144 -0.001 -0.006 0.003 49.3% 1.000",
        "lpips": "0.315 0.101 0.317 0.099 -0.002 -0.005 0.002 48.6% 1.000",
    },
}


def check_keys(actual, expected, label):
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise ValueError(f"{label}: expected {len(expected)}, got {len(actual)}; "
                         f"missing={missing[:3]}, unexpected={extra[:3]}")


def read_scores(path, index, paired=False):
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            scene = row["scene"]
            if scene in scores or scene not in index:
                raise ValueError(f"{path}: duplicate or unexpected scene {scene}")
            entry = index[scene]
            if paired:
                targets = [int(row["target"])]
            else:
                targets = list(map(int, row["target_indices"].split(",")))
                context = list(map(int, row["context_indices"].split(",")))
                if context != entry["context"]:
                    raise ValueError(f"{path}: wrong context for {scene}: {context}")
            if targets != entry["target"]:
                raise ValueError(f"{path}: wrong target for {scene}: {targets}")
            scores[scene] = row
    check_keys(scores, index, path)
    return scores


def png_pairs(roots, index, device):
    expected = {Path(s) / "color" / f"{v['target'][0]:06d}.png": s for s, v in index.items()}
    for root in roots:
        check_keys(target_images(root), expected, root)
    import torch

    for i, (rel, scene) in enumerate(sorted(expected.items()), 1):
        paths = [root / "images" / rel for root in roots]
        gts = [candidate for path in paths for candidate in (
            path.with_name(path.stem + "_gt.png"), path.parent.parent / "target" / path.name,
        ) if candidate.is_file()]
        if not gts:
            raise FileNotFoundError(f"No GT for {rel} under {roots}")
        gt = load_rgb(gts[0], device)
        if any(not torch.equal(gt, load_rgb(p, device)) for p in gts[1:]):
            raise ValueError(f"Conflicting target GT: {gts}")
        yield scene, [compute_metrics(gt, load_rgb(p, device)) for p in paths]
        if i % 20 == 0:
            print(f"[{i}/{len(index)}] target pairs evaluated", flush=True)


def pairs(args, index):
    roots = (args.baseline, args.ours)
    if args.source == "png":
        yield from png_pairs(roots, index, args.device)
    elif args.source == "paired":
        rows = read_scores(args.paired / "per_target.csv", index, paired=True)
        for scene, row in rows.items():
            yield scene, [{m: row[f"{prefix}_{m}"] for m in METRICS} for prefix in ("baseline", "ours")]
    else:
        a, b = [read_scores(root / "per_scene_metrics.csv", index) for root in roots]
        for scene in index:
            yield scene, (a[scene], b[scene])


def format_result(metric, result):
    n = 2 if metric == "psnr" else 3
    values = [result[k] for k in ("baseline_mean", "baseline_sd", "ours_mean", "ours_sd")]
    p = result["holm_adjusted_p"]
    return [*(f"{v:.{n}f}" for v in values), f"{result['improvement_mean']:+.{n}f}",
            *(f"{v:.{n}f}" for v in result["improvement_ci95"]),
            f"{result['win_rate']:.1%}", f"{p:.2e}" if p < 0.001 else f"{p:.3f}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--backbone", choices=REFERENCE, required=True)
    parser.add_argument("--source", choices=("png", "float", "paired"), required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--ours", type=Path)
    parser.add_argument("--paired", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.source == "paired":
        if not args.paired:
            parser.error("paired requires --paired pointing to the old per_target.csv directory")
        inputs = [args.paired.resolve()]
    else:
        if not args.baseline or not args.ours:
            parser.error("provide both --baseline and --ours")
        inputs = [args.baseline.resolve(), args.ours.resolve()]
        if inputs[0] == inputs[1]:
            parser.error("baseline and ours must be different directories")
    index = json.loads(args.index.read_text(encoding="utf-8"))
    if len(index) != 140 or any(not e or len(e["context"]) != 2 or len(e["target"]) != 1
                                or len(set(e["context"] + e["target"])) != 3 for e in index.values()):
        parser.error("expected 140 DL3DV scenes with two context views and one distinct target")
    print(f"{args.backbone}: source={args.source}, inputs={inputs}", flush=True)
    rows = []
    for scene, (base, ours) in pairs(args, index):
        row = {"scene": scene, "target": f"{index[scene]['target'][0]:06d}"}
        for m in METRICS:
            a, b = float(base[m]), float(ours[m])
            if not np.isfinite([a, b]).all():
                raise ValueError(f"{scene}: invalid {m}: {a}, {b}")
            row[f"baseline_{m}"], row[f"ours_{m}"] = a, b
            row[f"improvement_{m}"] = a - b if m == "lpips" else b - a
        rows.append(row)
    rows.sort(key=lambda row: row["scene"])
    stats = summarize(rows, 10000, np.random.default_rng(42))
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "per_target.csv", rows)
    write_csv(out / "per_scene.csv", [{"num_targets": 1, **r} for r in rows])
    report = {
        "backbone": args.backbone, "source": args.source, "inputs": list(map(str, inputs)),
        "index": str(args.index.resolve()), "num_scenes": len(rows), "num_targets": len(rows),
        "seed": 42, "bootstrap_resamples": 10000, "numpy": np.__version__, "scipy": scipy.__version__,
        "tests": "paired two-sided Wilcoxon, Holm within backbone; positive favors GSCompleter",
        "metrics": stats,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    table = []
    for m, result in stats.items():
        values = format_result(m, result)
        ref = REFERENCE[args.backbone][m].split()
        diff = [f"{key}: {old} -> {new}" for key, old, new in zip(COLUMNS, ref, values) if old != new]
        table.append({"backbone": args.backbone, "metric": m.upper(), **dict(zip(COLUMNS, values)),
                      "paper_to_rerun": "; ".join(diff) or "MATCH"})
        a, sd_a, b, sd_b, gain, lo, hi, win, p = values
        print(f"{m.upper():5} {a} +/- {sd_a} | {b} +/- {sd_b} | {gain} [{lo}, {hi}] | {win} | p_H={p}")
        print("  Table III -> rerun:", table[-1]["paper_to_rerun"])
    write_csv(out / "table_III.csv", table)
    print(f"Verified {len(rows)} scene/target pairs. Saved: {out.resolve()}")


if __name__ == "__main__":
    main()
