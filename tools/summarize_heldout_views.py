"""Compare the three DL3DV ablation variants on independent held-out views."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


METRICS = ("psnr", "ssim", "lpips")


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No held-out metrics in {path}")
    keyed = {}
    for row in rows:
        key = (row["scene"], int(row["heldout_index"]))
        if key in keyed:
            raise ValueError(f"Duplicate scene/view {key} in {path}")
        keyed[key] = row
    return keyed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--generated-only", type=Path, required=True)
    parser.add_argument("--ours", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    baseline = read_rows(args.baseline / "per_heldout_view_metrics.csv")
    generated = read_rows(args.generated_only / "per_heldout_view_metrics.csv")
    ours = read_rows(args.ours / "per_heldout_view_metrics.csv")
    if baseline.keys() != generated.keys() or baseline.keys() != ours.keys():
        raise ValueError("The three variants evaluated different scene/view pairs")
    paired = []
    scene_rows = defaultdict(list)
    for scene, view in sorted(baseline):
        base, direct, improved = baseline[(scene, view)], generated[(scene, view)], ours[(scene, view)]
        for field in ("context_indices", "completion_target"):
            if base[field] != direct[field] or base[field] != improved[field]:
                raise ValueError(f"Inconsistent {field} for {scene}/{view}")
        item = {"scene": scene, "heldout_index": view,
                "context_indices": base["context_indices"],
                "completion_target": base["completion_target"]}
        for metric in METRICS:
            b, d, o = float(base[metric]), float(direct[metric]), float(improved[metric])
            item.update({f"baseline_{metric}": b, f"generated_only_{metric}": d,
                         f"ours_{metric}": o, f"delta_generated_only_{metric}": d - b,
                         f"delta_ours_vs_generated_only_{metric}": o - d})
        paired.append(item)
        scene_rows[scene].append(item)

    index = json.loads(args.index.read_text(encoding="utf-8"))
    expected = len(index) if args.limit <= 0 else min(len(index), args.limit)
    if not set(scene_rows).issubset(index):
        raise ValueError("Metrics include scenes absent from the selected held-out index")
    if len(scene_rows) != expected:
        raise ValueError(f"Expected {expected} scenes but evaluated {len(scene_rows)}; check skipped scenes")
    for scene, rows in scene_rows.items():
        entry = index[scene]
        if sorted(row["heldout_index"] for row in rows) != sorted(entry["heldout"]):
            raise ValueError(f"{scene}: rendered views differ from the sampled index")
        for row in rows:
            for field, key in (("context_indices", "context"), ("completion_target", "target")):
                if row[field] != ",".join(map(str, sorted(entry[key]))):
                    raise ValueError(f"{scene}: {field} differs from the sampled index")
    counts = {len(rows) for rows in scene_rows.values()}
    if len(counts) != 1:
        raise ValueError(f"Scenes have different held-out view counts: {counts}")

    summary = {"num_scenes": len(scene_rows), "num_views": len(paired),
               "seed": index[paired[0]["scene"]]["heldout_seed"],
               "selection": "uniform_outside_context_interval_excluding_target",
               "views_per_scene": counts.pop(), "metrics": {}}
    for metric in METRICS:
        base = [mean(float(row[f"baseline_{metric}"]) for row in rows)
                for rows in scene_rows.values()]
        direct = [mean(float(row[f"generated_only_{metric}"]) for row in rows)
                  for rows in scene_rows.values()]
        ours_values = [mean(float(row[f"ours_{metric}"]) for row in rows)
                       for rows in scene_rows.values()]
        sign = -1 if metric == "lpips" else 1
        generated_gain = [sign * (d - b) for b, d in zip(base, direct)]
        integration_gain = [sign * (o - d) for d, o in zip(direct, ours_values)]
        summary["metrics"][metric] = {
            "baseline": mean(base), "generated_only": mean(direct), "ours": mean(ours_values),
            "generated_gain": mean(generated_gain),
            "integration_gain": mean(integration_gain),
            "integration_scene_win_rate": sum(value > 0 for value in integration_gain) / len(integration_gain),
        }
    with (args.baseline / "heldout_metrics_summary.json").open() as handle:
        base_summary = json.load(handle)
    with (args.generated_only / "heldout_metrics_summary.json").open() as handle:
        generated_summary = json.load(handle)
    with (args.ours / "heldout_metrics_summary.json").open() as handle:
        ours_summary = json.load(handle)
    summary["fid"] = {
        "baseline": base_summary["fid"], "generated_only": generated_summary["fid"],
        "ours": ours_summary["fid"],
    }

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "paired_heldout_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with (args.output / "paired_heldout_views.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=paired[0].keys())
        writer.writeheader()
        writer.writerows(paired)
    print(f"Paired held-out views: {len(paired)} across {len(scene_rows)} scenes")
    for metric, values in summary["metrics"].items():
        print(f"{metric.upper():5} baseline={values['baseline']:.4f} "
              f"generated-only={values['generated_only']:.4f} ours={values['ours']:.4f} "
              f"ours-vs-generated-only={values['integration_gain']:+.4f} "
              f"win={values['integration_scene_win_rate']:.1%}")
    print(f"FID baseline={summary['fid']['baseline']} "
          f"generated-only={summary['fid']['generated_only']} ours={summary['fid']['ours']}")
    print(f"Saved: {args.output / 'paired_heldout_summary.json'}")


if __name__ == "__main__":
    main()
