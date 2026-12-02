# Reproduce the path statistics in Figure 8

This example contains the five planned paths used in the paper's Block 4, task 01 comparison. Each row in `routes.csv` records one node of an unsmoothed path. Node numbers start at one. The three coordinates are in the shared scene's model units.

From the repository root, run:

```sh
python examples/figure8/reproduce.py
```

The script reads the archived routes, sums the Euclidean distances between consecutive 3D nodes, finds the maximum height, and locates the first node that differs from Global. GaGa first departs from Global at node 6 and Ours at node 17. Global peaks at 3.725 model units, Trace3D at 3.775, and the other three paths at 3.575.

These are offline planner outputs on MatrixCity. Recomputing the paths themselves requires the original occupancy, clearance, and semantic cost grids. The CSV contains the derived path coordinates only.
