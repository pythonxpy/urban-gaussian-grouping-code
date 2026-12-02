# Urban Gaussian Grouping

Reference implementations for *Global-Local Gaussian Instance Grouping and Uncertainty-Aware Semantic Risk Planning from Multi-View Aerial Imagery*. The project combines full-image and tiled aerial detections, associates building instances across views on fixed geometry, and uses semantic evidence to compare paths on a shared voxel map. [Project page](https://pythonxpy.github.io/urban-gaussian-grouping/)

## Run the examples

Use Python 3.10 or newer. From the repository root, run:

```sh
python -m pip install -e ".[field]"
python -m urban_gaussian_grouping demo
python examples/figure8/reproduce.py
python -m unittest discover -s tests -v
```

The first command installs NumPy and SciPy. The synthetic demo needs only NumPy and runs on the CPU. It retains detection rows `[1, 3]`, assigns 1,600 pixels to the building, and maps its two local view IDs to global building ID 3. The Figure 8 example uses the released paths from Block 4, Task 01 to check arc lengths and peak heights in model units. [Figure 8 example](examples/figure8/)

## From detections to instance masks

The experiment used 960 × 540 aerial images, a full-image pass and four 640 × 360 windows. The detection prompts were *building*, *road*, and *car*, with box and text thresholds of 0.30 and 0.25. For each frame:

1. Export detector proposals. Class IDs are 1 for building, 2 for road, and 3 for car. Boxes use continuous XYXY coordinates relative to their detection window. The full-image window is `[0,0,960,540]`. The four crop windows are available as `PAPER_WINDOWS` in `supervision.py`.
2. Run `python -m urban_gaussian_grouping fuse proposals.npz selected.npz`. Boxes within two pixels of an **internal** crop edge are discarded. The retained boxes are translated to full-image coordinates and compete within each class at NMS IoU 0.50.
3. Encode the full image with SAM and use each selected box as a prompt. For each box, select the binary mask with the highest predicted quality. Save the selected masks and scores in the same order as the output of step 2.
4. Run `python -m urban_gaussian_grouping assign masks.npz labels.npz`. Where masks overlap, each pixel goes to the mask with the largest product of detector confidence and mask quality. Uncovered pixels have ID 0.

| File | Arrays |
| --- | --- |
| `proposals.npz` | `boxes` and `windows` (N, 4), `detector_scores` and integer `classes` (N,), integer `image_shape` (height, width) |
| `selected.npz` | Full-image `boxes`, `detector_scores`, `classes`, and zero-based `source_indices` into the input arrays |
| `masks.npz` | Binary `masks` (K, H, W), `sam_scores`, `detector_scores`, and integer `classes` (K,) |
| `labels.npz` | `instance_ids` and `semantic_ids` (H, W). A positive instance ID refers to a selected mask's index + 1 |

The reference implementation uses input order to break exact detector-score ties and the later retained mask to break exact pixel-ownership ties. GPU NMS backends can choose a different proposal when scores tie. [Supervision code](urban_gaussian_grouping/supervision.py)

## Associate buildings across views

Prepare each camera's building-ID map, depth validity, expected optical-axis depth, pinhole intrinsics and world-to-camera pose on the same grid. The paper uses 480 × 270 association maps and candidate pairs drawn from the 16 nearest camera centers plus four neighboring frames on either side. Supply the chosen pairs to the following functions.

- `reproject_labels` takes a source label map, source and target depths, both 3 × 3 intrinsics and both 4 × 4 world-to-camera matrices. Set invalid depths to zero or NaN. A sample must agree with the target depth to within the larger of 0.02 model units and 2% of the target depth. Competing samples at the same destination pixel are depth ordered.
- `match_buildings` takes the two local maps and both reprojections. An edge needs at least 40 intersecting pixels in each direction and a bidirectional overlap coefficient of at least 0.50.
- `group_buildings` takes all local building nodes and the pooled edges. It links matches in descending score order while enforcing at most one instance per view in each group. Global building IDs begin at 3, reserving 0 for background or unknown, 1 for road and 2 for vehicle.

[Association code](urban_gaussian_grouping/association.py) · [Projection and association tests](tests/test_supervision.py)

## Plan on a shared voxel map

The planning inputs are aligned 3D arrays on the same voxel grid. Category probabilities use the channel order building, road, water, vehicle, unknown. `build_semantic_field` takes per-voxel probabilities, coverage and aggregated uncertainty and computes class-specific distance decay, an uncertainty adjustment and a bounded road bonus. This step uses SciPy. `traversable_mask` applies erosion, occupancy and clearance filtering. `plan_path` searches the resulting cost grid, and `path_cost_terms` reports length, clearance penalty and semantic penalty for a fixed path. [Planning code](urban_gaussian_grouping/planning.py) · [Planning tests](tests/test_planning.py)

## Release scope

This repository contains portable numerical kernels, examples and tests. Running the paper's full training and evaluation additionally requires the aerial dataset, external model checkpoints, per-view detector and SAM inference, the Gaussian reconstruction and identity-training pipeline, and the authors' dataset-specific preprocessing and evaluation jobs. Those assets and jobs are outside this release. Experimental settings and visual results are on the [project page](https://pythonxpy.github.io/urban-gaussian-grouping/).

The repository's original code is released under the [MIT License](LICENSE). External models, code and data are distributed by their respective maintainers.
