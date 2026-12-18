"""Measure how much of each GT-composited metric crop belongs to its ROI."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def find_mask(mask_root: Path, scene: str, target_id: int) -> Path:
    scene_name = Path(scene).name
    scene_tokens = {scene, scene_name}
    if len(scene_name) >= 32 and all(c in "0123456789abcdefABCDEF" for c in scene_name):
        scene_tokens.add(scene_name[:-len("/nerfstudio")])
    target = str(target_id)
    patterns = (f"view_*_{target}_tgt_align_mask.png",
                f"view_*_{target_id:06d}_tgt_align_mask.png")

    roots = [mask_root]
    debug_vis = mask_root / "debug" / "vis"
    if debug_vis.is_dir():
        roots.insert(0, debug_vis)
    matches = []
    for root in roots:
        for token in scene_tokens:
            scene_dir = root / token
            if scene_dir.is_dir():
                for pattern in patterns:
                    matches.extend(scene_dir.glob(pattern))
    if not matches:
        for root in roots:
            if root.is_dir():
                for pattern in patterns:
                    matches.extend(p for p in root.rglob(pattern) if p.parent.name in scene_tokens)
    matches = sorted(set(matches))
    if not matches:
        raise FileNotFoundError(f"No target mask for scene={scene}, target={target_id} under {mask_root}")
    return matches[0]


def region_stats(region: np.ndarray) -> dict:
    ys, xs = np.where(region)
    if not len(ys):
        raise ValueError("Selected region is empty")
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_area = (y1 - y0) * (x1 - x0)
    selected_area = int(region[y0:y1, x0:x1].sum())
    fraction = selected_area / crop_area
    return {
        "bbox_x0": x0,
        "bbox_y0": y0,
        "bbox_width": x1 - x0,
        "bbox_height": y1 - y0,
        "crop_pixels": crop_area,
        "region_pixels_in_crop": selected_area,
        "region_fraction_in_crop": fraction,
        "gt_shared_fraction_in_crop": 1.0 - fraction,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    index = json.loads(args.index.read_text(encoding="utf-8"))
    scenes = list(index)
    if args.limit > 0:
        scenes = scenes[:args.limit]

    rows = []
    for scene_no, scene in enumerate(scenes, 1):
        for target_id in index[scene]["target"]:
            mask_path = find_mask(args.mask_root, scene, target_id)
            with Image.open(mask_path) as image:
                coverage = np.asarray(image.convert("L"), dtype=np.float32) / 255.0 >= 0.5
            completion = ~coverage  # Existing masks: white=covered, black=hole.
            for region_name, region in (("completed", completion), ("observed", coverage)):
                rows.append({
                    "scene": scene,
                    "target": target_id,
                    "region": region_name,
                    "mask_path": str(mask_path),
                    "image_height": int(region.shape[0]),
                    "image_width": int(region.shape[1]),
                    **region_stats(region),
                })
        print(f"[{scene_no}/{len(scenes)}] {scene}")

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["region"]].append(row)
    summary = []
    for region_name, values in grouped.items():
        fractions = np.asarray([row["region_fraction_in_crop"] for row in values])
        shared = np.asarray([row["gt_shared_fraction_in_crop"] for row in values])
        summary.append({
            "region": region_name,
            "num_samples": len(values),
            "mean_region_fraction_in_crop": float(fractions.mean()),
            "std_region_fraction_in_crop": float(fractions.std(ddof=1)) if len(fractions) > 1 else 0.0,
            "median_region_fraction_in_crop": float(np.median(fractions)),
            "min_region_fraction_in_crop": float(fractions.min()),
            "max_region_fraction_in_crop": float(fractions.max()),
            "mean_gt_shared_fraction_in_crop": float(shared.mean()),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "per_sample_crop_ratios.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "crop_ratio_summary.json").write_text(
        json.dumps({"index": str(args.index), "mask_root": str(args.mask_root), "summary": summary}, indent=2),
        encoding="utf-8",
    )

    print("\nGeometric crop area composition before resize (bilinear resizing may blend boundary pixels)")
    for item in summary:
        print(
            f"{item['region']:>9} | N={item['num_samples']} | "
            f"ROI {item['mean_region_fraction_in_crop']:.1%} "
            f"+/- {item['std_region_fraction_in_crop']:.1%} | "
            f"GT-shared {item['mean_gt_shared_fraction_in_crop']:.1%}"
        )
    print(f"Saved: {args.output_dir / 'crop_ratio_summary.json'}")
    print(f"Saved: {args.output_dir / 'per_sample_crop_ratios.csv'}")


if __name__ == "__main__":
    main()
