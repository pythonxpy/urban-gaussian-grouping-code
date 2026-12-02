"""Run the reference example, or process exported proposals and full-image masks."""
import argparse
from pathlib import Path

import numpy as np

from .association import group_buildings, match_buildings
from .supervision import assign_pixels, fuse_proposals


def demo():
    """A hand-constructed two-view scene, independent of model weights."""
    boxes = np.array([[360, 80, 400, 120], [40, 80, 80, 120], [0, 10, 20, 30],
                      [20, 70, 70, 130]])
    windows = np.array([[0, 0, 960, 540]] + [[320, 0, 960, 360]] * 3)
    chosen = fuse_proposals(boxes, [.62, .91, .95, .8], [1, 1, 1, 2], windows, (540, 960))
    masks = np.zeros((len(chosen.boxes), 540, 960), dtype=bool)
    for i, (x0, y0, x1, y1) in enumerate(chosen.boxes.astype(int)):
        masks[i, y0:y1, x0:x1] = True
    ids, semantic = assign_pixels(masks, chosen.scores, [.98, .85], chosen.classes)
    first = np.where(semantic == 1, ids, 0)
    second = np.where(first > 0, 7, 0)
    # Two coincident synthetic cameras: back-projections are identity mappings.
    matches = match_buildings("view_a", "view_b", first, second, first, second)
    grouped = group_buildings([("view_a", 1), ("view_b", 7)], matches)
    print("Retained detection rows:", chosen.source_indices.tolist())
    print("Assigned building pixels:", np.count_nonzero(semantic == 1))
    print("Global building ID by view:", grouped)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="run a two-view synthetic example")
    for name, help_text in [("fuse", "select full-image boxes for mask prediction"),
                            ("assign", "resolve ownership from full-image masks")]:
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("input", type=Path, help="input NPZ (schema in README)")
        cmd.add_argument("output", type=Path, help="output NPZ")
    args = parser.parse_args(argv)
    if args.command == "demo":
        demo()
        return
    with np.load(args.input, allow_pickle=False) as data:
        if args.command == "fuse":
            result = fuse_proposals(data["boxes"], data["detector_scores"], data["classes"],
                                    data["windows"], data["image_shape"])
            arrays = dict(boxes=result.boxes, classes=result.classes,
                          detector_scores=result.scores, source_indices=result.source_indices)
        else:
            ids, semantics = assign_pixels(data["masks"], data["detector_scores"],
                                           data["sam_scores"], data["classes"])
            arrays = dict(instance_ids=ids, semantic_ids=semantics)
    with args.output.open("wb") as f:
        np.savez_compressed(f, **arrays)


if __name__ == "__main__":
    main()
