"""Summarize the original Figure 8 paths using only the Python standard library."""

import csv
from collections import defaultdict
from math import dist
from pathlib import Path


def main():
    routes = defaultdict(list)
    with Path(__file__).with_name("routes.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            path = routes[row["method"]]
            if int(row["node"]) != len(path) + 1:
                raise ValueError(f"Unexpected node order for {row['method']}")
            path.append(tuple(float(row[axis]) for axis in ("x", "y", "z")))

    baseline = routes["Global"]
    print(f"{'Method':<14} {'Nodes':>5} {'Arc length':>12} {'Peak Z':>9} {'First difference vs Global':>27}")
    for method, path in routes.items():
        if (path[0], path[-1]) != (baseline[0], baseline[-1]):
            raise ValueError(f"Unexpected endpoints for {method}")
        length = sum(dist(a, b) for a, b in zip(path, path[1:]))
        peak = max(point[2] for point in path)
        first = next((i for i, (a, b) in enumerate(zip(path, baseline), start=1) if a != b), None)
        print(f"{method:<14} {len(path):>5} {length:>12.6f} {peak:>9.3f} {str(first or '-'):>27}")


if __name__ == "__main__":
    main()
