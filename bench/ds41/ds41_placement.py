#!/usr/bin/env python3
"""Build a DeepSeek V4.1 expert placement whose primary (R9700) experts are the most-routed in a route-count CSV.
Every other expert stays secondary (resident on the APU); routing itself is unchanged.
Usage: ds41_placement.py <counts.csv> <out.json> [--hot 1120] [--mode global|layer] [--eval other.csv]
"""
import argparse, collections, json

ap = argparse.ArgumentParser()
ap.add_argument("counts")
ap.add_argument("out")
ap.add_argument("--hot", type=int, default=1120)
ap.add_argument("--mode", choices=["global", "layer"], default="global")
ap.add_argument("--min", type=int, default=12, help="primary experts per layer at least (global mode)")
ap.add_argument("--layers", type=int, default=40)
ap.add_argument("--experts", type=int, default=384)
ap.add_argument("--eval", help="route-count CSV to score the placement on")
a = ap.parse_args()

def load(path):
    c = collections.Counter()
    for line in open(path):
        l, e, n = map(int, line.split(","))
        c[(l, e)] += n
    return c

counts = load(a.counts)
pairs = [(l, e) for l in range(a.layers) for e in range(a.experts)]
if a.mode == "global":
    # Every route costs the same wherever its layer is: take the most-routed
    # pairs, after each layer's --min most-routed (decode runs every layer).
    hot = set()
    for l in range(a.layers):
        hot |= set(sorted(((l, e) for e in range(a.experts)), key=lambda p: -counts[p])[:a.min])
    for p in sorted(pairs, key=lambda p: -counts[p]):
        if len(hot) >= a.hot:
            break
        hot.add(p)
else:
    per = a.hot // a.layers
    hot = set()
    for l in range(a.layers):
        hot |= set(sorted(((l, e) for e in range(a.experts)), key=lambda p: -counts[p])[:per])
owners = ["primary" if p in hot else "secondary" for p in pairs]
json.dump({"owners": owners}, open(a.out, "w"))
per_layer = collections.Counter(l for l, _ in hot)
print(f"primary {len(hot)}; per layer min {min(per_layer.values())} max {max(per_layer.values())}")
for name, path in [("calibration", a.counts)] + ([("eval", a.eval)] if a.eval else []):
    c = load(path)
    tot = sum(c.values())
    print(f"{name}: primary share {sum(c[p] for p in hot) / tot:.3f}")
