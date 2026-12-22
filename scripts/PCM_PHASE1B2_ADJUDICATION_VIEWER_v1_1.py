#!/usr/bin/env python3
"""
PCM_PHASE1B2_ADJUDICATION_VIEWER_v1_1.py

Phase 1B.2 adjudication-quality viewer for petroclival-compatible meningioma review.\n\nv1.1 fixes the BraTS inventory T2 column name: path_t2w.
"""

from pathlib import Path
import argparse
import gc
import random

import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


HARD_DISCORDANT_ORDERS = [4, 6, 7, 8, 12, 18, 20, 21, 22, 23, 28, 30, 32, 33, 41, 42, 47]
USER_UNCERTAIN_ORDERS = [2, 13, 29, 49, 50, 51, 52]
RANDOM_SEED = 20260919
N_MASKED_CONTROLS = 6
OFFSET_MM = 6.0


def find_existing(root: Path, candidates):
    for rel in candidates:
        p = root / rel
        if p.exists():
            return p
    return None


def load_inputs(root: Path):
    sample_csv = find_existing(root, [
        Path("derived/manual_review/phase1b_calibration_review/phase1b_calibration_sample.csv"),
        Path("derived/manual_review/phase1b_calibration_sample.csv"),
    ])
    inventory_csv = find_existing(root, [
        Path("derived/inventory/brats_case_inventory.csv"),
        Path("derived/brats_case_inventory.csv"),
    ])
    if sample_csv is None:
        raise FileNotFoundError("Could not locate phase1b_calibration_sample.csv")
    if inventory_csv is None:
        raise FileNotFoundError("Could not locate brats_case_inventory.csv")

    sample = pd.read_csv(sample_csv)
    inventory = pd.read_csv(inventory_csv)

    required_sample = {
        "phase1b_review_order", "case_id", "lesion_id",
        "component_rank_by_core_volume", "path_t1c", "path_seg"
    }
    missing = sorted(required_sample - set(sample.columns))
    if missing:
        raise ValueError(f"Phase 1B sample is missing columns: {missing}")
    if "case_id" not in inventory.columns:
        raise ValueError("Inventory lacks case_id")
    # Phase 0 uses BraTS modality naming: path_t2w = T2-weighted, path_t2f = T2-FLAIR.
    # Older viewer drafts incorrectly expected a column named path_t2.
    if "path_t2w" not in inventory.columns and "path_t2" not in inventory.columns:
        raise ValueError(
            "Inventory lacks a T2-weighted path column. Expected path_t2w "
            "(current Phase 0 schema) or path_t2 (legacy schema)."
        )
    return sample, inventory


def select_cases(sample: pd.DataFrame):
    flagged = set(HARD_DISCORDANT_ORDERS + USER_UNCERTAIN_ORDERS)
    pool = sample[~sample["phase1b_review_order"].astype(int).isin(flagged)].copy()

    rng = random.Random(RANDOM_SEED)
    pool_orders = pool["phase1b_review_order"].astype(int).tolist()
    controls = rng.sample(pool_orders, min(N_MASKED_CONTROLS, len(pool_orders)))

    selected_orders = HARD_DISCORDANT_ORDERS + USER_UNCERTAIN_ORDERS + controls
    selected = sample[sample["phase1b_review_order"].astype(int).isin(selected_orders)].copy()

    reason_map = {x: "prior_hard_discordance" for x in HARD_DISCORDANT_ORDERS}
    reason_map.update({x: "prior_reader1_uncertain" for x in USER_UNCERTAIN_ORDERS})
    reason_map.update({x: "masked_control" for x in controls})
    selected["_selection_reason"] = selected["phase1b_review_order"].astype(int).map(reason_map)

    records = selected.to_dict("records")
    rng2 = random.Random(RANDOM_SEED + 1)
    rng2.shuffle(records)
    selected = pd.DataFrame(records).reset_index(drop=True)
    selected.insert(0, "adjudication_id", [f"A{i:02d}" for i in range(1, len(selected) + 1)])
    return selected, controls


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


def canonical_data(path: Path, dtype=None):
    img = nib.load(str(path))
    can = nib.as_closest_canonical(img)
    arr = np.asanyarray(can.dataobj)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return can, arr


def robust_window(arr):
    vals = arr[np.isfinite(arr) & (arr > 0)]
    if vals.size < 10:
        lo = float(np.nanmin(arr))
        hi = float(np.nanmax(arr))
    else:
        lo, hi = np.percentile(vals, [1.0, 99.5])
    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi) or hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def extract_plane(arr, plane, idx):
    # Canonical array is RAS+: axis0=R, axis1=A, axis2=S.
    # Transpose + origin='lower' yields the labeled display conventions below.
    if plane == "sagittal":
        sl = arr[idx, :, :].T
        labels = ("P", "A", "I", "S")
    elif plane == "coronal":
        sl = arr[:, idx, :].T
        labels = ("L", "R", "I", "S")
    elif plane == "axial":
        sl = arr[:, :, idx].T
        labels = ("L", "R", "P", "A")
    else:
        raise ValueError(plane)
    return sl, labels


def axis_for_plane(plane):
    return {"sagittal": 0, "coronal": 1, "axial": 2}[plane]


def annotate_orientation(ax, labels):
    left, right, bottom, top = labels
    ax.text(0.01, 0.50, left, transform=ax.transAxes, ha="left", va="center",
            fontsize=8, fontweight="bold")
    ax.text(0.99, 0.50, right, transform=ax.transAxes, ha="right", va="center",
            fontsize=8, fontweight="bold")
    ax.text(0.50, 0.01, bottom, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8, fontweight="bold")
    ax.text(0.50, 0.99, top, transform=ax.transAxes, ha="center", va="top",
            fontsize=8, fontweight="bold")


def show_panel(ax, image, mask, plane, idx, title, vmin, vmax):
    im, labels = extract_plane(image, plane, idx)
    ma, _ = extract_plane(mask.astype(np.uint8), plane, idx)

    ax.imshow(im, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    if np.any(ma):
        ax.contour(ma, levels=[0.5], linewidths=1.1)

    annotate_orientation(ax, labels)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def make_case_figure(rec, inv_row, out_pdf, min_component_voxels=50, offset_mm=OFFSET_MM):
    case_id = str(rec["case_id"])
    lesion_id = str(rec["lesion_id"])
    rank = int(rec["component_rank_by_core_volume"])

    t1_img, t1 = canonical_data(Path(str(rec["path_t1c"])), np.float32)
    t2_col = "path_t2w" if "path_t2w" in inv_row.index else "path_t2"
    t2_path = Path(str(inv_row[t2_col]))
    t2_img, t2 = canonical_data(t2_path, np.float32)
    seg_img, seg = canonical_data(Path(str(rec["path_seg"])))

    if not (t1.shape == t2.shape == seg.shape):
        raise ValueError(f"Canonical shape mismatch: T1c={t1.shape}, T2={t2.shape}, seg={seg.shape}")

    t1_codes = nib.aff2axcodes(t1_img.affine)
    t2_codes = nib.aff2axcodes(t2_img.affine)
    seg_codes = nib.aff2axcodes(seg_img.affine)
    if tuple(t1_codes) != ("R", "A", "S") or tuple(t2_codes) != ("R", "A", "S") or tuple(seg_codes) != ("R", "A", "S"):
        raise ValueError(f"Canonical orientation check failed: {t1_codes}, {t2_codes}, {seg_codes}")

    cc, comps = sorted_core_components(seg, min_component_voxels=min_component_voxels)
    if rank < 1 or rank > len(comps):
        raise ValueError(f"Component rank {rank} unavailable; found {len(comps)} components")

    comp_id = comps[rank - 1][0]
    mask = cc == comp_id
    coords = np.argwhere(mask)
    if coords.size == 0:
        raise ValueError("Selected lesion component is empty")

    centroid_vox = coords.mean(axis=0)
    c = np.round(centroid_vox).astype(int)
    centroid_world = nib.affines.apply_affine(t1_img.affine, centroid_vox)

    zooms = np.array(t1_img.header.get_zooms()[:3], dtype=float)
    offsets_vox = np.maximum(1, np.round(offset_mm / zooms).astype(int))

    t1_window = robust_window(t1)
    t2_window = robust_window(t2)

    planes = ["sagittal", "coronal", "axial"]
    fig, axes = plt.subplots(4, 3, figsize=(11.0, 11.5))

    for col, plane in enumerate(planes):
        axis = axis_for_plane(plane)
        center = int(c[axis])

        for row, mult in enumerate([-1, 0, 1]):
            idx = int(np.clip(center + mult * offsets_vox[axis], 0, t1.shape[axis] - 1))
            signed_mm = mult * offset_mm
            title = f"T1c {plane} {signed_mm:+.0f} mm" if mult else f"T1c {plane} CENTER"
            show_panel(
                axes[row, col], t1, mask, plane, idx, title,
                t1_window[0], t1_window[1]
            )

        show_panel(
            axes[3, col], t2, mask, plane, center,
            f"T2 {plane} CENTER", t2_window[0], t2_window[1]
        )

    fig.suptitle(
        f"{rec['adjudication_id']} | {case_id} | {lesion_id}\n"
        f"Canonical RAS+ | centroid RAS mm = "
        f"({centroid_world[0]:.1f}, {centroid_world[1]:.1f}, {centroid_world[2]:.1f}) | "
        f"core volume = {float(rec.get('core_volume_cm3', np.nan)):.2f} cm³",
        fontsize=11
    )

    fig.text(
        0.5, 0.015,
        "Classify PETROCLIVAL-COMPATIBLE on available MRI as YES / PROBABLE / NO / UNCERTAIN. "
        "Do not use prior Phase 1B labels.",
        ha="center", va="bottom", fontsize=9
    )

    fig.tight_layout(rect=[0.03, 0.04, 0.97, 0.94])
    out_pdf.savefig(fig, dpi=160)
    plt.close(fig)

    del t1, t2, seg, cc, mask, coords, t1_img, t2_img, seg_img
    gc.collect()

    return {
        "adjudication_id": rec["adjudication_id"],
        "case_id": case_id,
        "lesion_id": lesion_id,
        "centroid_R_mm": float(centroid_world[0]),
        "centroid_A_mm": float(centroid_world[1]),
        "centroid_S_mm": float(centroid_world[2]),
        "orientation": "RAS+",
    }


def make_cover_page(pdf, n_cases):
    fig = plt.figure(figsize=(11.0, 8.5))
    fig.text(0.08, 0.90, "PCM Phase 1B.2 — Blinded Adjudication Review", fontsize=18, fontweight="bold")

    body = (
        f"Cases in this packet: {n_cases}\n\n"
        "Display convention\n"
        "• All MRI volumes and segmentations are reoriented to canonical RAS+ before slicing.\n"
        "• Sagittal panels: P left, A right, I bottom, S top.\n"
        "• Coronal panels: L left, R right, I bottom, S top.\n"
        "• Axial panels: L left, R right, P bottom, A top.\n"
        f"• T1c: approximately -{OFFSET_MM:.0f}, 0, and +{OFFSET_MM:.0f} mm around lesion centroid.\n"
        "• T2: centered slice in each plane.\n"
        "• Contour: selected tumor-core connected component (BraTS labels 1 + 3).\n\n"
        "Reader classification\n"
        "YES — clearly compatible with petroclival epicenter/origin on available MRI.\n"
        "PROBABLE — likely compatible, but available images do not establish origin confidently.\n"
        "NO — localization is clearly non-petroclival.\n"
        "UNCERTAIN — montage remains insufficient for classification.\n\n"
        "Previous labels, previous review order, selection stratum, and disagreement status "
        "are intentionally omitted."
    )
    fig.text(0.08, 0.82, body, fontsize=11, va="top", linespacing=1.45)
    fig.text(0.08, 0.08, "Research calibration viewer — not for clinical diagnosis.", fontsize=9)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--min-component-voxels", type=int, default=50)
    ap.add_argument("--offset-mm", type=float, default=OFFSET_MM)
    args = ap.parse_args()

    root = Path(args.project_root).expanduser().resolve()
    sample, inventory = load_inputs(root)
    selected, controls = select_cases(sample)
    inv_map = inventory.drop_duplicates("case_id").set_index("case_id")

    outdir = root / "derived" / "manual_review" / "phase1b2_adjudication"
    outdir.mkdir(parents=True, exist_ok=True)

    pdf_path = outdir / "PCM_PHASE1B2_BLINDED_ADJUDICATION.pdf"
    reader_csv = outdir / "PCM_PHASE1B2_READER_SHEET.csv"
    key_dir = outdir / "_LOCKED_KEY_DO_NOT_OPEN_BEFORE_READING"
    key_dir.mkdir(parents=True, exist_ok=True)
    key_csv = key_dir / "PCM_PHASE1B2_INTERNAL_KEY.csv"
    failures_csv = outdir / "PCM_PHASE1B2_FAILURES.csv"
    summary_txt = outdir / "phase1b2_summary.txt"

    reader = selected[["adjudication_id", "case_id", "lesion_id"]].copy()
    reader["reader_label"] = ""
    reader["confidence_1_to_5"] = ""
    reader["anatomic_note"] = ""
    reader.to_csv(reader_csv, index=False)

    selected[
        ["adjudication_id", "case_id", "lesion_id", "phase1b_review_order", "_selection_reason"]
    ].to_csv(key_csv, index=False)

    failures = []
    geometry = []

    with PdfPages(pdf_path) as pdf:
        make_cover_page(pdf, len(selected))

        for i, rec in selected.iterrows():
            case_id = str(rec["case_id"])
            try:
                if case_id not in inv_map.index:
                    raise KeyError(f"{case_id} missing from inventory")
                geo = make_case_figure(
                    rec,
                    inv_map.loc[case_id],
                    pdf,
                    min_component_voxels=args.min_component_voxels,
                    offset_mm=args.offset_mm
                )
                geometry.append(geo)
            except Exception as exc:
                failures.append({
                    "adjudication_id": rec["adjudication_id"],
                    "case_id": case_id,
                    "lesion_id": rec["lesion_id"],
                    "error": repr(exc),
                })

            done = i + 1
            if done == 1 or done % 5 == 0 or done == len(selected):
                print(f"Phase 1B.2: rendered {done}/{len(selected)} cases | failures={len(failures)}", flush=True)

    pd.DataFrame(failures).to_csv(failures_csv, index=False)
    if geometry:
        pd.DataFrame(geometry).to_csv(outdir / "PCM_PHASE1B2_GEOMETRY_CHECK.csv", index=False)

    summary = f"""PCM PHASE 1B.2 ADJUDICATION SUMMARY
====================================
Cases selected: {len(selected)}
Prior hard-discordance cases included: {len(HARD_DISCORDANT_ORDERS)}
Prior reader-1 uncertain cases included: {len(USER_UNCERTAIN_ORDERS)}
Masked calibration controls included: {len(controls)}
PDF pages expected: {len(selected) + 1}
Failures: {len(failures)}

Reader-facing outputs:
- {pdf_path}
- {reader_csv}

Internal blinded key:
- {key_csv}

IMPORTANT:
Do not open the internal key until both readers have completed the new blinded read.
"""
    summary_txt.write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
