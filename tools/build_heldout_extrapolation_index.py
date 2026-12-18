"""Keep scenes with held-out views toward the completion target."""

import argparse
import json
from pathlib import Path


def select_views(entry, window, offset, count):
    context = entry["context"]
    target = entry["target"]
    if len(context) != 2 or context[0] == context[1] or len(target) != 1:
        raise ValueError("Expected two distinct context views and one target")
    left, right = sorted(context)
    if target[0] > right:
        candidates = list(range(right + offset, min(target[0], window)))
    elif target[0] < left:
        candidates = [i for i in range(left - offset, target[0], -1) if 0 <= i < window]
    else:
        raise ValueError("Completion target must be outside the context interval")
    return sorted(candidates[:count]) if len(candidates) >= count else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--offset", type=int, default=2)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    if min(args.window, args.offset, args.count) < 1:
        parser.error("window, offset, and count must be positive")
    index = json.loads(args.input.read_text(encoding="utf-8"))
    selected = {}
    heldout_views = {}
    for scene, entry in index.items():
        views = select_views(entry, args.window, args.offset, args.count)
        if views:
            selected[scene] = entry
            heldout_views[scene] = views
    if not selected:
        parser.error("No scenes have the requested held-out views")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {len(selected)}/{len(index)} scenes; excluded {len(index) - len(selected)}")
    print(f"Held-out view indices: {sorted(set(v for views in heldout_views.values() for v in views))}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
