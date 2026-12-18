"""Sample held-out frames uniformly outside the two input frames' interval."""

import argparse
import json
import random
from pathlib import Path


def select_views(entry, window, count, rng):
    context = entry["context"]
    target = entry["target"]
    if len(context) != 2 or context[0] == context[1] or len(target) != 1:
        raise ValueError("Expected two distinct context views and one target")
    left, right = sorted(context)
    if target[0] in context:
        raise ValueError("Completion target must differ from the input views")
    candidates = [i for i in range(window) if (i < left or i > right) and i != target[0]]
    return sorted(rng.sample(candidates, count)) if len(candidates) >= count else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    if min(args.window, args.count) < 1:
        parser.error("window and count must be positive")
    if args.input.resolve() == args.output.resolve():
        parser.error("Do not overwrite the original evaluation index")
    index = json.loads(args.input.read_text(encoding="utf-8"))
    selected = {}
    for scene, entry in index.items():
        if entry is None:
            continue
        # Each draw is independent of JSON order, data loader workers and inference RNGs.
        rng = random.Random(f"{args.seed}:{scene}")
        views = select_views(entry, args.window, args.count, rng)
        if views:
            selected[scene] = {**entry, "heldout": views, "heldout_seed": args.seed}
    if not selected:
        parser.error("No scenes have the requested held-out views")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {len(selected)}/{len(index)} scenes; excluded {len(index) - len(selected)}")
    print(f"Uniform extrapolation sampling, seed={args.seed}, window={args.window}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
