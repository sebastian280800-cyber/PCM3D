#!/usr/bin/env python3
"""
PCM_PHASE1A_PRESCREEN_v1_1_LOW_MEMORY.py

Phase 1A for the open-data petroclival-compatible meningioma project.

Purpose
-------
Create an AUDITABLE, deliberately broad geometric prescreen for lesions that
intersect a lower-central/posterior skull-base search region in standardized
BraTS/SRI24 space. This script DOES NOT diagnose or classify a lesion as a
petroclival meningioma. Every retained lesion requires manual anatomical review.

Inputs (created by PCM_PHASE0_BOOTSTRAP_v1_2.py)
-------------------------------------------------
  derived/inventory/brats_case_inventory.csv
  derived/geometry/brats_lesion_geometry.csv

Outputs
-------
  derived/manual_review/phase1a_petroclival_prescreen.csv
  derived/manual_review/phase1a_manual_review_queue.csv
  derived/manual_review/phase1a_summary.txt
  derived/manual_review/phase1a_review/index.html
  derived/manual_review/phase1a_review/png/*.png

The geometric search region is expressed in anatomical normalized coordinates:
  LR: 0=left, 1=right
  PA: 0=posterior, 1=anterior
  IS: 0=inferior, 1=superior

Default broad search box:
  LR 0.20-0.80
  PA 0.05-0.70
  IS 0.00-0.58

Default core search box (used only for prioritization):
  LR 0.30-0.70
  PA 0.10-0.60
  IS 0.00-0.48

These boxes are intentionally permissive and are NOT a validated petroclival
anatomical atlas. They are a triage device to reduce the review burden before
manual confirmation and later atlas-based modeling.
"""

from __future__ import annotations

import argparse
import gc
import html
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage


def require_nibabel():
    try:
        import nibabel as nib
    except ImportError as exc:
        raise SystemExit("ERROR: nibabel is required: python -m pip install nibabel") from exc
    return nib


def require_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("ERROR: matplotlib is required for review montages: python -m pip install matplotlib") from exc
    return plt


def project_files(root: Path) -> Dict[str, Path]:
    return {
        "inventory": root / "derived/inventory/brats_case_inventory.csv",
        "geometry": root / "derived/geometry/brats_lesion_geometry.csv",
        "manual": root / "derived/manual_review",
    }


def load_inputs(root: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    p = project_files(root)
    for key in ["inventory", "geometry"]:
        if not p[key].exists() or p[key].stat().st_size == 0:
            raise SystemExit(f"ERROR: Missing/empty {key}: {p[key]}")
    inv = pd.read_csv(p["inventory"])
    geo = pd.read_csv(p["geometry"])
    required_inv = {"case_id", "path_seg", "path_t1c"}
    required_geo = {"case_id", "lesion_id", "component_rank_by_core_volume", "core_volume_cm3"}
    if not required_inv.issubset(inv.columns):
        raise SystemExit(f"ERROR: Inventory missing columns: {sorted(required_inv - set(inv.columns))}")
    if not required_geo.issubset(geo.columns):
        raise SystemExit(f"ERROR: Geometry missing columns: {sorted(required_geo - set(geo.columns))}")
    return inv, geo


def sorted_core_components(seg: np.ndarray, min_component_voxels: int = 50):
    core = np.isin(seg, [1, 3])
    cc, n_cc = ndimage.label(core)
    comps = []
    for comp_id in range(1, n_cc + 1):
        nvox = int(np.sum(cc == comp_id))
        if nvox >= min_component_voxels:
            comps.append((comp_id, nvox))
    comps.sort(key=lambda x: x[1], reverse=True)
    return cc, comps


def anatomical_fraction_volumes(shape: Tuple[int, int, int], axcodes: Tuple[str, str, str]):
    """Return 3 arrays whose voxel values are LR, PA, IS normalized fractions."""
    axis_to_frac = {}
    for axis, (n, code) in enumerate(zip(shape, axcodes)):
        f = np.linspace(0.0, 1.0, n, dtype=np.float32)
        if code in ("L", "P", "I"):
            # Positive voxel direction goes toward the named negative anatomical side;
            # reverse so our standardized fractions always increase L->R, P->A, I->S.
            f = 1.0 - f
        if code in ("L", "R"):
            axis_to_frac["LR"] = (axis, f)
        elif code in ("P", "A"):
            axis_to_frac["PA"] = (axis, f)
        elif code in ("I", "S"):
            axis_to_frac["IS"] = (axis, f)
    if set(axis_to_frac) != {"LR", "PA", "IS"}:
        raise ValueError(f"Could not map affine orientation codes to LR/PA/IS: {axcodes}")
    return axis_to_frac


def fractions_for_coords(coords: np.ndarray, shape: Tuple[int, int, int], axcodes: Tuple[str, str, str]):
    mapping = anatomical_fraction_volumes(shape, axcodes)
    out = {}
    for name, (axis, f) in mapping.items():
        vals = f[coords[:, axis]]
        out[name] = vals
    return out


def box_membership(fracs: Dict[str, np.ndarray], box: Dict[str, Tuple[float, float]]) -> np.ndarray:
    m = np.ones(len(next(iter(fracs.values()))), dtype=bool)
    for name in ["LR", "PA", "IS"]:
        lo, hi = box[name]
        m &= (fracs[name] >= lo) & (fracs[name] <= hi)
    return m


def lesion_spatial_metrics(mask: np.ndarray, axcodes: Tuple[str, str, str], broad_box, core_box) -> Dict[str, float]:
    coords = np.argwhere(mask)
    if len(coords) == 0:
        raise ValueError("Empty lesion component")
    fr = fractions_for_coords(coords, mask.shape, axcodes)
    broad = box_membership(fr, broad_box)
    core = box_membership(fr, core_box)
    centroid = {k: float(np.mean(v)) for k, v in fr.items()}
    mins = {k: float(np.min(v)) for k, v in fr.items()}
    maxs = {k: float(np.max(v)) for k, v in fr.items()}

    broad_overlap = float(np.mean(broad))
    core_overlap = float(np.mean(core))
    broad_vox = int(np.sum(broad))
    core_vox = int(np.sum(core))

    # Distance-to-midline style measure in normalized LR space; 0 = midline.
    min_midline_distance = float(np.min(np.abs(fr["LR"] - 0.5)))
    centroid_midline_distance = abs(centroid["LR"] - 0.5)

    # Priority score is only a queue ordering tool; it is not a risk or diagnosis score.
    # Strongest weight goes to actual overlap with the more specific core box.
    score = (
        4.0 * min(core_overlap * 20.0, 1.0)
        + 2.5 * min(broad_overlap * 10.0, 1.0)
        + 1.5 * max(0.0, 1.0 - centroid_midline_distance / 0.30)
        + 1.0 * max(0.0, 1.0 - max(0.0, centroid["IS"] - 0.55) / 0.45)
    )

    return {
        "orientation_codes": "".join(axcodes),
        "centroid_LR_frac": centroid["LR"],
        "centroid_PA_frac": centroid["PA"],
        "centroid_IS_frac": centroid["IS"],
        "min_LR_frac": mins["LR"], "max_LR_frac": maxs["LR"],
        "min_PA_frac": mins["PA"], "max_PA_frac": maxs["PA"],
        "min_IS_frac": mins["IS"], "max_IS_frac": maxs["IS"],
        "broad_roi_overlap_fraction": broad_overlap,
        "core_roi_overlap_fraction": core_overlap,
        "broad_roi_overlap_voxels": broad_vox,
        "core_roi_overlap_voxels": core_vox,
        "min_midline_distance_frac": min_midline_distance,
        "centroid_midline_distance_frac": centroid_midline_distance,
        "review_priority_score": float(score),
    }


def make_montage(t1c_path: Path, seg_path: Path, component_rank: int, out_png: Path, min_component_voxels: int = 50):
    nib = require_nibabel()
    plt = require_matplotlib()
    timg = nib.load(str(t1c_path))
    simg = nib.load(str(seg_path))
    t1 = np.asanyarray(timg.dataobj).astype(np.float32)
    seg = np.asanyarray(simg.dataobj)
    cc, comps = sorted_core_components(seg, min_component_voxels=min_component_voxels)
    if component_rank < 1 or component_rank > len(comps):
        raise ValueError(f"Component rank {component_rank} not available; {len(comps)} components")
    comp_id = comps[component_rank - 1][0]
    mask = cc == comp_id
    coords = np.argwhere(mask)
    c = np.round(coords.mean(axis=0)).astype(int)

    # Robust display range from non-zero voxels.
    nz = t1[t1 > 0]
    if nz.size:
        lo, hi = np.percentile(nz, [1, 99.5])
    else:
        lo, hi = float(np.min(t1)), float(np.max(t1))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.min(t1)), float(np.max(t1) + 1e-6)

    slices = [
        (t1[c[0], :, :], mask[c[0], :, :], "Sagittal-like"),
        (t1[:, c[1], :], mask[:, c[1], :], "Coronal-like"),
        (t1[:, :, c[2]], mask[:, :, c[2]], "Axial-like"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    for ax, (im, ma, title) in zip(axes, slices):
        imr = np.rot90(im)
        mar = np.rot90(ma.astype(float))
        ax.imshow(imr, cmap="gray", vmin=lo, vmax=hi)
        if np.any(mar):
            ax.contour(mar, levels=[0.5], linewidths=1.1)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    axcodes = require_nibabel().aff2axcodes(timg.affine)
    fig.suptitle(f"{seg_path.parent.name} | component rank {component_rank} | orientation {''.join(axcodes)}", fontsize=10)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)


def run(root: Path, max_montages: int, min_volume_cm3: float, min_component_voxels: int):
    nib = require_nibabel()
    inv, geo = load_inputs(root)
    manual = root / "derived/manual_review"
    review_dir = manual / "phase1a_review"
    png_dir = review_dir / "png"
    manual.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)

    inv_map = inv.set_index("case_id").to_dict(orient="index")

    broad_box = {"LR": (0.20, 0.80), "PA": (0.05, 0.70), "IS": (0.00, 0.58)}
    core_box = {"LR": (0.30, 0.70), "PA": (0.10, 0.60), "IS": (0.00, 0.48)}

    rows: List[Dict[str, object]] = []
    failures: List[Dict[str, object]] = []
    # Low-memory processing: one case at a time. Do NOT cache all segmentations.
    grouped = geo.groupby("case_id", sort=False)
    n_cases = int(geo["case_id"].nunique())

    for case_index, (case_id_raw, case_geo) in enumerate(grouped, start=1):
        case_id = str(case_id_raw)
        case = inv_map.get(case_id)
        if not case:
            for _, rec in case_geo.iterrows():
                failures.append({"case_id": case_id, "lesion_id": str(rec["lesion_id"]), "error": "case not in inventory"})
            continue

        seg_path = Path(str(case["path_seg"]))
        img = seg = cc = comps = None
        try:
            img = nib.load(str(seg_path))
            seg = np.asanyarray(img.dataobj)
            axcodes = nib.aff2axcodes(img.affine)
            cc, comps = sorted_core_components(seg, min_component_voxels=min_component_voxels)

            for _, rec in case_geo.iterrows():
                lesion_id = str(rec["lesion_id"])
                rank = int(rec["component_rank_by_core_volume"])
                try:
                    if rank < 1 or rank > len(comps):
                        raise ValueError(f"rank {rank} exceeds reconstructed component count {len(comps)}")
                    comp_id = comps[rank - 1][0]
                    mask = cc == comp_id
                    m = lesion_spatial_metrics(mask, axcodes, broad_box, core_box)
                    out = dict(rec)
                    out.update(m)
                    out["path_t1c"] = str(case["path_t1c"])
                    out["path_seg"] = str(case["path_seg"])
                    out["broad_geometric_candidate"] = bool(m["broad_roi_overlap_voxels"] > 0 and float(rec["core_volume_cm3"]) >= min_volume_cm3)
                    out["core_geometric_candidate"] = bool(m["core_roi_overlap_voxels"] > 0 and float(rec["core_volume_cm3"]) >= min_volume_cm3)
                    out["manual_review_required"] = bool(out["broad_geometric_candidate"])
                    out["manual_petroclival_compatible"] = ""
                    out["manual_confidence_1_to_5"] = ""
                    out["manual_exclusion_reason"] = ""
                    out["manual_notes"] = ""
                    rows.append(out)
                    del mask
                except Exception as exc:
                    failures.append({"case_id": case_id, "lesion_id": lesion_id, "error": repr(exc)})
        except Exception as exc:
            for _, rec in case_geo.iterrows():
                failures.append({"case_id": case_id, "lesion_id": str(rec["lesion_id"]), "error": f"case load/component analysis: {repr(exc)}"})
        finally:
            del img, seg, cc, comps
            gc.collect()

        if case_index == 1 or case_index % 25 == 0 or case_index == n_cases:
            print(f"Phase 1A prescreen: processed {case_index}/{n_cases} cases | lesion rows={len(rows)} | failures={len(failures)}", flush=True)

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("ERROR: Phase 1A produced no lesion rows.")

    # Queue: broad candidates first, then higher overlap/priority, then larger lesion.
    queue = df[df["broad_geometric_candidate"]].copy()
    queue = queue.sort_values(
        ["core_geometric_candidate", "review_priority_score", "core_roi_overlap_fraction", "core_volume_cm3"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    queue.insert(0, "review_order", np.arange(1, len(queue) + 1))

    out_all = manual / "phase1a_petroclival_prescreen.csv"
    out_queue = manual / "phase1a_manual_review_queue.csv"
    out_fail = manual / "phase1a_failures.csv"
    df.to_csv(out_all, index=False)
    queue.to_csv(out_queue, index=False)
    pd.DataFrame(failures).to_csv(out_fail, index=False)

    # Generate montages for the highest-priority lesions.
    montage_rows = []
    for _, rec in queue.head(max_montages).iterrows():
        lesion_id = str(rec["lesion_id"])
        png = png_dir / f"{int(rec['review_order']):04d}_{lesion_id}.png"
        try:
            make_montage(Path(str(rec["path_t1c"])), Path(str(rec["path_seg"])), int(rec["component_rank_by_core_volume"]), png, min_component_voxels)
            montage_rows.append((rec, png))
        except Exception as exc:
            failures.append({"case_id": rec["case_id"], "lesion_id": lesion_id, "error": f"montage: {repr(exc)}"})

    pd.DataFrame(failures).to_csv(out_fail, index=False)

    # Simple offline HTML review index.
    html_path = review_dir / "index.html"
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>PCM Phase 1A Review</title>",
        "<style>body{font-family:Arial,sans-serif;margin:24px;max-width:1200px} .case{margin:28px 0;padding-bottom:24px;border-bottom:1px solid #ccc} img{max-width:100%;height:auto} table{border-collapse:collapse}td,th{padding:4px 8px;border:1px solid #ddd;font-size:13px}</style></head><body>",
        "<h1>PCM Phase 1A manual review queue</h1>",
        "<p><b>Important:</b> geometric candidate status is triage only. It is not a petroclival diagnosis or final inclusion decision.</p>",
        f"<p>Total lesion components: {len(df)} | Broad candidates: {len(queue)} | Core-box candidates: {int(queue['core_geometric_candidate'].sum()) if len(queue) else 0}</p>",
    ]
    for rec, png in montage_rows:
        rel = png.relative_to(review_dir)
        parts.append("<div class='case'>")
        parts.append(f"<h2>#{int(rec['review_order'])} — {html.escape(str(rec['lesion_id']))}</h2>")
        parts.append(f"<img src='{html.escape(str(rel))}'>")
        parts.append("<table>")
        fields = [
            ("Case", rec["case_id"]),
            ("Core volume cm3", f"{float(rec['core_volume_cm3']):.2f}"),
            ("Core ROI overlap", f"{float(rec['core_roi_overlap_fraction']):.4f}"),
            ("Broad ROI overlap", f"{float(rec['broad_roi_overlap_fraction']):.4f}"),
            ("Priority score", f"{float(rec['review_priority_score']):.2f}"),
            ("Orientation", rec["orientation_codes"]),
        ]
        for k, v in fields:
            parts.append(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>")
        parts.append("</table></div>")
    parts.append("</body></html>")
    html_path.write_text("\n".join(parts), encoding="utf-8")

    case_candidates = queue["case_id"].nunique() if len(queue) else 0
    core_case_candidates = queue.loc[queue["core_geometric_candidate"], "case_id"].nunique() if len(queue) else 0
    summary = (
        "PCM PHASE 1A PRESCREEN SUMMARY\n"
        "==============================\n"
        f"Total lesion components evaluated: {len(df)}\n"
        f"Total unique cases represented: {df['case_id'].nunique()}\n"
        f"Broad geometric candidate lesions: {len(queue)}\n"
        f"Broad geometric candidate cases: {case_candidates}\n"
        f"Core-box candidate lesions: {int(queue['core_geometric_candidate'].sum()) if len(queue) else 0}\n"
        f"Core-box candidate cases: {core_case_candidates}\n"
        f"Montages generated: {len(montage_rows)}\n"
        f"Failures: {len(failures)}\n\n"
        "Interpretation: candidate status is intentionally broad geometric triage only.\n"
        "Final petroclival-compatible inclusion requires manual anatomical review.\n"
        f"Review queue: {out_queue}\n"
        f"Offline HTML: {html_path}\n"
    )
    (manual / "phase1a_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description="Phase 1A broad petroclival-compatible geometric prescreen + manual review queue")
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--max-montages", type=int, default=100, help="Generate review PNGs for top N broad candidates; use 0 for prescreen-only run")
    parser.add_argument("--min-volume-cm3", type=float, default=0.20, help="Minimum core volume for review queue")
    parser.add_argument("--min-component-voxels", type=int, default=50, help="Must match Phase 0 geometry component threshold")
    args = parser.parse_args()
    run(args.project_root.expanduser().resolve(), args.max_montages, args.min_volume_cm3, args.min_component_voxels)


if __name__ == "__main__":
    main()
