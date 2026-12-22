#!/usr/bin/env python3
"""
PCM_PHASE1B_REVIEW_v1_0.py

Generate a low-memory, stratified manual-review set from the Phase 1A queue.
This script does NOT rerun the 1,000-case prescreen. It reads the existing
Phase 1A CSVs, selects a stratified sample, and creates T1c + tumor-contour
montages plus an offline HTML review index.

Purpose:
- Calibrate the petroclival-compatible definition using actual anatomy.
- Avoid tightening the ROI blindly.
- Sample high-priority core-box candidates, lower-priority core-box candidates,
  and broad-only candidates.
"""

from pathlib import Path
import argparse
import html
import gc

import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage
import matplotlib.pyplot as plt


def sorted_core_components(seg, min_component_voxels=50):
    core = np.isin(seg, [1, 3])
    structure = ndimage.generate_binary_structure(3, 2)
    cc, n = ndimage.label(core, structure=structure)
    comps = []
    for k in range(1, n + 1):
        nvox = int(np.sum(cc == k))
        if nvox >= min_component_voxels:
            comps.append((k, nvox))
    comps.sort(key=lambda x: x[1], reverse=True)
    return cc, comps


def montage(t1c_path, seg_path, component_rank, out_png, min_component_voxels=50):
    timg = nib.load(str(t1c_path))
    simg = nib.load(str(seg_path))
    t1 = np.asanyarray(timg.dataobj).astype(np.float32)
    seg = np.asanyarray(simg.dataobj)

    cc, comps = sorted_core_components(seg, min_component_voxels)
    if component_rank < 1 or component_rank > len(comps):
        raise ValueError(f"component rank {component_rank} not available")

    comp_id = comps[component_rank - 1][0]
    mask = cc == comp_id
    coords = np.argwhere(mask)
    c = np.round(coords.mean(axis=0)).astype(int)

    nz = t1[t1 > 0]
    if nz.size:
        lo, hi = np.percentile(nz, [1, 99.5])
    else:
        lo, hi = float(np.min(t1)), float(np.max(t1))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.min(t1)), float(np.max(t1) + 1e-6)

    slices = [
        (t1[c[0], :, :], mask[c[0], :, :], "Plane 1"),
        (t1[:, c[1], :], mask[:, c[1], :], "Plane 2"),
        (t1[:, :, c[2]], mask[:, :, c[2]], "Plane 3"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    for ax, (im, ma, title) in zip(axes, slices):
        imr = np.rot90(im)
        mar = np.rot90(ma.astype(float))
        ax.imshow(imr, cmap="gray", vmin=lo, vmax=hi)
        if np.any(mar):
            ax.contour(mar, levels=[0.5], linewidths=1.2)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    axcodes = nib.aff2axcodes(timg.affine)
    fig.suptitle(
        f"{Path(seg_path).parent.name} | component {component_rank} | orientation {''.join(axcodes)}",
        fontsize=10
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)

    del t1, seg, cc, mask, coords, timg, simg
    gc.collect()


def choose_stratified(queue, n_high=40, n_mid=30, n_broad_only=30):
    q = queue.copy()

    core = q[q["core_geometric_candidate"].astype(bool)].copy()
    broad_only = q[
        q["broad_geometric_candidate"].astype(bool)
        & ~q["core_geometric_candidate"].astype(bool)
    ].copy()

    core = core.sort_values(
        ["review_priority_score", "core_roi_overlap_fraction", "core_volume_cm3"],
        ascending=[False, False, False]
    )

    # High-priority core candidates.
    high = core.head(min(n_high, len(core))).copy()
    high["review_stratum"] = "high_core"

    # Middle of the core distribution rather than simply the next N.
    remaining = core.iloc[len(high):].copy()
    if len(remaining) and n_mid > 0:
        idx = np.linspace(0, len(remaining) - 1, min(n_mid, len(remaining))).round().astype(int)
        mid = remaining.iloc[idx].drop_duplicates(subset=["lesion_id"]).copy()
    else:
        mid = remaining.head(0).copy()
    mid["review_stratum"] = "mid_core"

    # Broad-only lesions: sample across their priority distribution.
    broad_only = broad_only.sort_values(
        ["review_priority_score", "broad_roi_overlap_fraction", "core_volume_cm3"],
        ascending=[False, False, False]
    )
    if len(broad_only) and n_broad_only > 0:
        idx = np.linspace(0, len(broad_only) - 1, min(n_broad_only, len(broad_only))).round().astype(int)
        bo = broad_only.iloc[idx].drop_duplicates(subset=["lesion_id"]).copy()
    else:
        bo = broad_only.head(0).copy()
    bo["review_stratum"] = "broad_only"

    sample = pd.concat([high, mid, bo], ignore_index=True)
    sample = sample.drop_duplicates(subset=["lesion_id"]).reset_index(drop=True)
    sample.insert(0, "phase1b_review_order", np.arange(1, len(sample) + 1))

    for col in [
        "manual_petroclival_compatible",
        "manual_confidence_1_to_5",
        "manual_exclusion_reason",
        "manual_notes",
    ]:
        if col not in sample.columns:
            sample[col] = ""

    return sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--n-high", type=int, default=40)
    ap.add_argument("--n-mid", type=int, default=30)
    ap.add_argument("--n-broad-only", type=int, default=30)
    ap.add_argument("--min-component-voxels", type=int, default=50)
    args = ap.parse_args()

    root = Path(args.project_root).expanduser().resolve()
    manual = root / "derived" / "manual_review"
    queue_csv = manual / "phase1a_manual_review_queue.csv"

    if not queue_csv.exists():
        raise SystemExit(f"Missing Phase 1A queue: {queue_csv}")

    queue = pd.read_csv(queue_csv)
    sample = choose_stratified(
        queue,
        n_high=args.n_high,
        n_mid=args.n_mid,
        n_broad_only=args.n_broad_only,
    )

    outdir = manual / "phase1b_calibration_review"
    pngdir = outdir / "png"
    outdir.mkdir(parents=True, exist_ok=True)
    pngdir.mkdir(parents=True, exist_ok=True)

    sample_csv = outdir / "phase1b_calibration_sample.csv"
    sample.to_csv(sample_csv, index=False)

    failures = []
    html_rows = []

    total = len(sample)
    for i, rec in sample.iterrows():
        order = int(rec["phase1b_review_order"])
        lesion_id = str(rec["lesion_id"])
        png = pngdir / f"{order:03d}_{lesion_id}.png"

        try:
            montage(
                Path(str(rec["path_t1c"])),
                Path(str(rec["path_seg"])),
                int(rec["component_rank_by_core_volume"]),
                png,
                args.min_component_voxels,
            )
            html_rows.append((rec, png))
        except Exception as exc:
            failures.append({
                "lesion_id": lesion_id,
                "case_id": rec.get("case_id", ""),
                "error": repr(exc),
            })

        if order == 1 or order % 10 == 0 or order == total:
            print(f"Phase 1B review images: {order}/{total}", flush=True)

    pd.DataFrame(failures).to_csv(outdir / "phase1b_failures.csv", index=False)

    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>PCM Phase 1B Calibration Review</title>",
        "<style>",
        "body{font-family:Arial,sans-serif;margin:24px;max-width:1200px}",
        ".case{margin:30px 0;padding-bottom:26px;border-bottom:1px solid #bbb}",
        "img{max-width:100%;height:auto}",
        "table{border-collapse:collapse;margin-top:8px}",
        "td,th{padding:5px 8px;border:1px solid #ddd;font-size:13px}",
        ".high_core{border-left:5px solid #444;padding-left:12px}",
        ".mid_core{border-left:5px solid #888;padding-left:12px}",
        ".broad_only{border-left:5px solid #bbb;padding-left:12px}",
        "</style></head><body>",
        "<h1>PCM Phase 1B calibration review</h1>",
        "<p>This is a calibration sample, not a diagnostic label set. "
        "Use the CSV to record manual classification, confidence, exclusion reason, and notes.</p>",
    ]

    for rec, png in html_rows:
        rel = png.relative_to(outdir)
        cls = html.escape(str(rec["review_stratum"]))
        parts.append(f"<div class='case {cls}'>")
        parts.append(
            f"<h2>#{int(rec['phase1b_review_order'])} — "
            f"{html.escape(str(rec['lesion_id']))} — {cls}</h2>"
        )
        parts.append(f"<img src='{html.escape(str(rel))}'>")
        parts.append("<table>")
        show = [
            ("case_id", rec.get("case_id")),
            ("review_priority_score", rec.get("review_priority_score")),
            ("core_volume_cm3", rec.get("core_volume_cm3")),
            ("centroid_LR_frac", rec.get("centroid_LR_frac")),
            ("centroid_PA_frac", rec.get("centroid_PA_frac")),
            ("centroid_IS_frac", rec.get("centroid_IS_frac")),
            ("broad_overlap", rec.get("broad_roi_overlap_fraction")),
            ("core_overlap", rec.get("core_roi_overlap_fraction")),
        ]
        for k, v in show:
            parts.append(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>")
        parts.append("</table></div>")

    parts.append("</body></html>")
    (outdir / "index.html").write_text("\n".join(parts), encoding="utf-8")

    counts = sample["review_stratum"].value_counts().to_dict()
    summary = f"""PCM PHASE 1B CALIBRATION REVIEW
================================
Total review lesions: {len(sample)}
High-priority core: {counts.get('high_core', 0)}
Mid-distribution core: {counts.get('mid_core', 0)}
Broad-only controls: {counts.get('broad_only', 0)}
Montages generated: {len(html_rows)}
Failures: {len(failures)}

Outputs:
- {sample_csv}
- {outdir / 'index.html'}
"""
    (outdir / "phase1b_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
