# PCM3D · Skull base corridor geometry

How accurately can a sampled line recover the length of its intersection with a 3-D structure? This benchmark gives the line an exact answer first. It then measures the discrepancy introduced by sampling.

[Run the notebook](walkthrough.ipynb) · [Inspect the geometry](phantom.py) · [Read the tests](test_phantom.py)

![A synthetic axial section with twelve rays and the sampling errors for three inclinations of the ray at 210 degrees](geometry.svg)

**Synthetic benchmark.** Three ellipsoids stand in for a bounding surface, an offset target and an intervening structure. The dimensions are arbitrary. This independent educational implementation contains no scans, anatomical atlases, patient observations, research scripts or study results. It cannot evaluate a surgical approach.

## Reproduce the example

Run from this directory with Python 3.10 or later. The scripts use only the standard library.

```bash
python phantom.py --step 0.25
python figure.py
python -m unittest discover -v
```

The first command writes [one row per direction](phantom.py) to `outputs/rays.csv` and a run summary to `outputs/summary.json`. The second rebuilds the figure at the default resolution. To compare resolutions, run `python phantom.py --step 0.125 --out outputs/finer`.

| Quantity | Default run |
|---|---:|
| Directions | 36 |
| Directions crossing the insert | 3 |
| Largest absolute length error | 0.1874 mm |
| Exact insert length at 210° bearing and 0° elevation | 16.4228 mm |
| Sampled length at the same direction | 16.4466 mm |

## Geometry

The origin is the centre of the target. Bearing increases from +x towards +y, and elevation is positive towards +z. Each half-line uses a unit direction, so its parameter has units of millimetres. Substituting the line into the equation of each ellipsoid gives a quadratic. The roots identify the two boundary crossings.

1. Measure depth from the outer shell to the near target boundary.
2. Clip the insert interval to that segment. Tangency has zero length.
3. Divide the segment into equal intervals no longer than the selected step. Count midpoints inside the insert and multiply by the actual interval width.
4. Compare this estimate with the exact clipped length.

A convex insert produces at most one interval along a line. Each end contributes at most half a sample of rounding error, so the total absolute error is bounded by one step. The test checks this bound at five resolutions. Smaller steps tighten the bound but individual errors can fluctuate.

**What the comparison isolates.** Both methods use the same exact shell and target endpoints. The measured error covers insert sampling alone. It excludes voxelization, segmentation, registration and every source of anatomical uncertainty.

## Verification

Ten tests cover analytic distances, tangency, missing or clipped intersections, invalid inputs, numerical accuracy, output consistency and deterministic figure generation. The walkthrough uses the same functions and requires a Jupyter kernel. Code and documentation were developed with AI assistance as a technical demonstration.
