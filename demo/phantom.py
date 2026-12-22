"""An analytic reference for ray measurements on a synthetic 3-D phantom."""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

Vector = tuple[float, float, float]


def unit(v: Vector) -> Vector:
    length = math.hypot(*v)
    if len(v) != 3 or not math.isfinite(length) or length == 0:
        raise ValueError("Expected a finite, nonzero 3-D direction")
    return tuple(a / length for a in v)


def point(origin: Vector, direction: Vector, t: float) -> Vector:
    return tuple(a + t * b for a, b in zip(origin, direction))


@dataclass(frozen=True)
class Ellipsoid:
    center: Vector
    radii: Vector

    def __post_init__(self):
        if len(self.center) != 3 or len(self.radii) != 3:
            raise ValueError("Three coordinates and three radii required")
        if not all(map(math.isfinite, (*self.center, *self.radii))) or min(self.radii) <= 0:
            raise ValueError("Use finite coordinates and positive, finite radii")

    def contains(self, xyz: Vector) -> bool:
        return sum(((x - c) / r) ** 2 for x, c, r in zip(xyz, self.center, self.radii)) <= 1

    def interval(self, origin: Vector, direction: Vector) -> tuple[float, float] | None:
        """Signed distances in mm along the infinite line, ordered from low to high."""
        if len(origin) != 3 or not all(map(math.isfinite, origin)):
            raise ValueError("Expected a finite 3-D origin")
        u = unit(direction)
        v = [x / r for x, r in zip(u, self.radii)]
        w = [(x - c) / r for x, c, r in zip(origin, self.center, self.radii)]
        a = sum(x*x for x in v)
        b = sum(x*y for x, y in zip(v, w))
        c = sum(x*x for x in w) - 1
        discriminant = b*b - a*c
        if discriminant < -1e-14 * max(b*b, abs(a*c)):
            return None
        half = math.sqrt(max(0.0, discriminant)) / a
        return (-b/a - half, -b/a + half)


SHELL = Ellipsoid((0, 0, 0), (50, 42, 35))
TARGET = Ellipsoid((13, 6, 3), (6, 8, 5))
INSERT = Ellipsoid((-5, -4, 0), (8, 10, 15))


def direction(bearing: float, elevation: float) -> Vector:
    """Bearing runs counterclockwise from +x. Elevation is measured from the xy plane."""
    b, e = map(math.radians, (bearing, elevation))
    return unit((math.cos(b)*math.cos(e), math.sin(b)*math.cos(e), math.sin(e)))


def measure(vector: Vector, shell=SHELL, target=TARGET, insert=INSERT):
    """Follow a half-line outward from the target centre and clip to the shell."""
    start = target.center
    u = unit(vector)
    outer = shell.interval(start, u)
    inner = target.interval(start, u)
    if outer is None or outer[0] >= 0 or outer[1] <= inner[1]:
        raise ValueError("Target must start inside the shell and exit before it")
    lo, hi = inner[1], outer[1]
    hit = insert.interval(start, u)
    overlap = 0.0 if hit is None else max(0.0, min(hi, hit[1]) - max(lo, hit[0]))
    return lo, hi, overlap


def sampled_overlap(vector: Vector, max_step_mm: float, insert=INSERT) -> float:
    """Independent midpoint quadrature over the analytic target-to-shell interval."""
    if not math.isfinite(max_step_mm) or max_step_mm <= 0:
        raise ValueError("Step must be positive and finite")
    lo, hi, _ = measure(vector, insert=insert)
    n = math.ceil((hi-lo) / max_step_mm)
    step = (hi-lo)/n
    u = unit(vector)
    hits = sum(insert.contains(point(TARGET.center, u, lo+(i+0.5)*step)) for i in range(n))
    return hits * step


def sweep(step=0.25):
    for elevation in (-25, 0, 25):
        for bearing in range(0, 360, 30):
            u = direction(bearing, elevation)
            lo, hi, length = measure(u)
            estimate = sampled_overlap(u, step)
            yield dict(bearing_deg=bearing, elevation_deg=elevation, depth_mm=hi-lo,
                       insert_mm=length, midpoint_mm=estimate, error_mm=abs(estimate-length))


def run(folder: Path, step=0.25):
    rows = list(sweep(step))
    worst = max(row["error_mm"] for row in rows)
    if worst > step + 1e-10:
        raise RuntimeError("Midpoint error exceeds one sampling interval")
    report = dict(synthetic=True, rays=len(rows), max_step_mm=step,
                  rays_crossing_insert=sum(r["insert_mm"] > 0 for r in rows),
                  maximum_absolute_error_mm=worst)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "rays.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (folder / "summary.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--step", type=float, default=0.25, help="Maximum interval in mm")
    args = parser.parse_args()
    print(json.dumps(run(args.out, args.step), indent=2))
