#!/usr/bin/env python3
"""
PCM_PHASE1B3_ATLAS_ADJUDICATION_v1_1.py

Phase 1B.3:
- downloads/extracts the public SRI24 unstripped NIfTI atlas (or uses a local copy),
- reads the locked Phase 1B.2 key now that the blind has been broken,
- selects the eight prior hard binary disagreements plus four masked controls,
- renumbers them B01... in deterministic random order,
- overlays each patient's tumor component onto the SRI24 unstripped atlas,
- produces a blinded atlas-assisted adjudication PDF.

The operational definition is stored separately and must be read before opening the PDF.
"""

from pathlib import Path
import argparse
import gc
import io
import random
import shutil
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.processing import resample_from_to
from scipy import ndimage
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


SRI24_URL = "https://www.nitrc.org/frs/download.php/4502/sri24_anatomy_unstripped_nifti.zip"
HARD_A_IDS = ["A11", "A13", "A16", "A17", "A23", "A25", "A27", "A29"]
N_CONTROLS = 4
SEED = 20260919
OFFSET_MM = 6.0


def find_one(root, candidates):
    for rel in candidates:
        p = root / rel
        if p.exists():
            return p
    return None


def download_file(url, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 PCM-open-data-research/1.0"}
    )
    with urllib.request.urlopen(req, timeout=120) as r, open(out, "wb") as f:
        total = r.headers.get("Content-Length")
        total = int(total) if total else None
        done = 0
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\rDownloading SRI24: {done/1e6:.1f}/{total/1e6:.1f} MB", end="", flush=True)
            else:
                print(f"\rDownloading SRI24: {done/1e6:.1f} MB", end="", flush=True)
    print()


def ensure_sri24(project_root):
    atlas_root = project_root / "atlases" / "sri24_unstripped"
    atlas_root.mkdir(parents=True, exist_ok=True)

    nii = list(atlas_root.rglob("*.nii")) + list(atlas_root.rglob("*.nii.gz"))
    if nii:
        return choose_atlas_nifti(nii)

    zip_path = atlas_root / "sri24_anatomy_unstripped_nifti.zip"
    if not zip_path.exists():
        print("SRI24 unstripped atlas not found. Downloading from NITRC...")
        try:
            download_file(SRI24_URL, zip_path)
        except Exception as exc:
            raise RuntimeError(
                "Automatic SRI24 download failed. Download "
                "'sri24_anatomy_unstripped_nifti.zip' manually from the SRI24 NITRC "
                "file list and place it in:\n"
                f"{atlas_root}\nOriginal error: {exc!r}"
            )

    print("Extracting SRI24 atlas...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(atlas_root)

    nii = list(atlas_root.rglob("*.nii")) + list(atlas_root.rglob("*.nii.gz"))
    if not nii:
        raise RuntimeError(f"No NIfTI files found after extracting {zip_path}")
    return choose_atlas_nifti(nii)


def choose_atlas_nifti(files):
    # Prefer structural T1-like anatomy; avoid labels/tissue masks if present.
    def score(p):
        n = p.name.lower()
        s = 0
        if "t1" in n:
            s += 20
        if "anatom" in n:
            s += 10
        if "template" in n:
            s += 5
        if "label" in n or "tissue" in n or "mask" in n:
            s -= 50
        try:
            s += min(p.stat().st_size / (1024**2), 20)
        except Exception:
            pass
        return s
    return max(files, key=score)


def load_tables(root):
    b2_dir = root / "derived" / "manual_review" / "phase1b2_adjudication"
    key = b2_dir / "_LOCKED_KEY_DO_NOT_OPEN_BEFORE_READING" / "PCM_PHASE1B2_INTERNAL_KEY.csv"
    sample = root / "derived" / "manual_review" / "phase1b_calibration_review" / "phase1b_calibration_sample.csv"
    inventory = root / "derived" / "inventory" / "brats_case_inventory.csv"

    for p in (key, sample, inventory):
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")

    return pd.read_csv(key), pd.read_csv(sample), pd.read_csv(inventory)


def build_selection(key, sample):
    if not set(HARD_A_IDS).issubset(set(key["adjudication_id"].astype(str))):
        missing = sorted(set(HARD_A_IDS) - set(key["adjudication_id"].astype(str)))
        raise ValueError(f"Phase 1B.2 key is missing expected adjudication IDs: {missing}")

    hard = key[key["adjudication_id"].astype(str).isin(HARD_A_IDS)].copy()

    pool = key[~key["adjudication_id"].astype(str).isin(HARD_A_IDS)].copy()
    rng = random.Random(SEED)
    pool_ids = pool["adjudication_id"].astype(str).tolist()
    control_ids = rng.sample(pool_ids, min(N_CONTROLS, len(pool_ids)))
    controls = pool[pool["adjudication_id"].astype(str).isin(control_ids)].copy()

    chosen = pd.concat([hard, controls], ignore_index=True)
    chosen["_phase1b3_reason"] = np.where(
        chosen["adjudication_id"].astype(str).isin(HARD_A_IDS),
        "prior_hard_binary_disagreement",
        "masked_control"
    )

    # Attach Phase 1B lesion metadata/paths.
    merge_cols = [
        "case_id", "lesion_id", "component_rank_by_core_volume",
        "path_t1c", "path_seg", "core_volume_cm3"
    ]
    chosen = chosen.merge(sample[merge_cols], on=["case_id", "lesion_id"], how="left", validate="one_to_one")

    if chosen["path_seg"].isna().any():
        bad = chosen[chosen["path_seg"].isna()][["case_id","lesion_id"]]
        raise ValueError(f"Could not map some selected lesions back to Phase 1B sample:\n{bad}")

    records = chosen.to_dict("records")
    rng2 = random.Random(SEED + 33)
    rng2.shuffle(records)
    out = pd.DataFrame(records)
    out.insert(0, "phase1b3_id", [f"B{i:02d}" for i in range(1, len(out) + 1)])
    return out, control_ids


def sorted_core_components(seg, min_component_voxels=50):
    core = np.isin(seg, [1, 3])
    cc, n = ndimage.label(core, structure=ndimage.generate_binary_structure(3, 2))
    comps = []
    for k in range(1, n + 1):
        nvox = int(np.sum(cc == k))
        if nvox >= min_component_voxels:
            comps.append((k, nvox))
    comps.sort(key=lambda x: x[1], reverse=True)
    return cc, comps


def canonical_data(path, dtype=None):
    img = nib.as_closest_canonical(nib.load(str(path)))
    arr = np.asanyarray(img.dataobj)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return img, arr


def load_sri24_structural_3d(atlas_path):
    """
    Load SRI24 unstripped anatomy as a 3D image suitable for spatial resampling.

    The NITRC unstripped anatomy package may contain a multivolume NIfTI.
    Passing a 4D atlas to a 3D BraTS target causes the 5x5-vs-4x4 affine
    mismatch seen in Phase 1B.3 v1.0.

    For atlas-context visualization, if the selected NIfTI is 4D, use the
    first structural volume as the 3D anatomical reference. Tumor geometry
    remains entirely patient-derived.
    """
    raw = nib.load(str(atlas_path))
    raw_shape = raw.shape

    if raw.ndim == 3:
        img3 = raw
        selected_volume = None
    elif raw.ndim == 4:
        if raw_shape[3] < 1:
            raise ValueError(f"SRI24 4D atlas has invalid shape: {raw_shape}")
        data3 = np.asanyarray(raw.dataobj[..., 0])
        hdr = raw.header.copy()
        hdr.set_data_shape(data3.shape)
        img3 = nib.Nifti1Image(data3, raw.affine, header=hdr)
        selected_volume = 0
    else:
        raise ValueError(
            f"Unsupported SRI24 dimensionality: ndim={raw.ndim}, shape={raw_shape}. "
            "Expected 3D or 4D anatomy."
        )

    img3 = nib.as_closest_canonical(img3)
    if img3.ndim != 3:
        raise ValueError(
            f"SRI24 reduction failed; canonical atlas remains {img3.ndim}D "
            f"with shape {img3.shape}"
        )

    return img3, raw_shape, selected_volume


def robust_window(arr):
    vals = arr[np.isfinite(arr)]
    # For unstripped atlas keep bone/scalp context; include broad nonzero distribution.
    vals = vals[vals != 0]
    if vals.size < 20:
        lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    else:
        lo, hi = np.percentile(vals, [0.5, 99.7])
    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi) or hi <= lo:
        hi = lo + 1
    return lo, hi


def extract_plane(arr, plane, idx):
    if plane == "sagittal":
        return arr[idx, :, :].T, ("P","A","I","S")
    if plane == "coronal":
        return arr[:, idx, :].T, ("L","R","I","S")
    if plane == "axial":
        return arr[:, :, idx].T, ("L","R","P","A")
    raise ValueError(plane)


def axis_for_plane(plane):
    return {"sagittal": 0, "coronal": 1, "axial": 2}[plane]


def orient(ax, labels):
    left,right,bottom,top = labels
    kw = dict(transform=ax.transAxes, fontsize=8, fontweight="bold")
    ax.text(.01,.5,left,ha="left",va="center",**kw)
    ax.text(.99,.5,right,ha="right",va="center",**kw)
    ax.text(.5,.01,bottom,ha="center",va="bottom",**kw)
    ax.text(.5,.99,top,ha="center",va="top",**kw)


def panel(ax, image, mask, plane, idx, title, window):
    im, labs = extract_plane(image, plane, idx)
    ma, _ = extract_plane(mask.astype(np.uint8), plane, idx)
    ax.imshow(im, cmap="gray", origin="lower", vmin=window[0], vmax=window[1])
    if np.any(ma):
        ax.contour(ma, levels=[0.5], linewidths=1.2)
    orient(ax, labs)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])


def render_case(pdf, rec, invrow, atlas_img, min_component_voxels=50):
    t1_img, t1 = canonical_data(Path(str(rec["path_t1c"])), np.float32)
    seg_img, seg = canonical_data(Path(str(rec["path_seg"])))
    t2_col = "path_t2w" if "path_t2w" in invrow.index else "path_t2"
    t2_img, t2 = canonical_data(Path(str(invrow[t2_col])), np.float32)

    if not (t1.shape == t2.shape == seg.shape):
        raise ValueError(f"Patient shape mismatch T1c={t1.shape}, T2={t2.shape}, seg={seg.shape}")

    cc, comps = sorted_core_components(seg, min_component_voxels)
    rank = int(rec["component_rank_by_core_volume"])
    if rank < 1 or rank > len(comps):
        raise ValueError(f"Component rank {rank} unavailable")
    mask = cc == comps[rank-1][0]

    coords = np.argwhere(mask)
    centroid = coords.mean(axis=0)
    c = np.round(centroid).astype(int)
    zooms = np.array(t1_img.header.get_zooms()[:3], float)
    off = np.maximum(1, np.round(OFFSET_MM / zooms).astype(int))

    # Resample the 3D unstripped SRI24 anatomical reference into the
    # exact canonical patient grid.
    if atlas_img.ndim != 3:
        raise ValueError(
            f"Internal error: atlas passed to resample_from_to is {atlas_img.ndim}D "
            f"with shape {atlas_img.shape}; expected 3D."
        )
    if t1_img.ndim != 3:
        raise ValueError(
            f"Internal error: patient T1c is {t1_img.ndim}D "
            f"with shape {t1_img.shape}; expected 3D."
        )

    atlas_res_img = resample_from_to(
        atlas_img,
        (tuple(t1_img.shape[:3]), t1_img.affine),
        order=1
    )
    atlas_res = np.asanyarray(atlas_res_img.dataobj).astype(np.float32, copy=False)

    t1w = robust_window(t1)
    t2w = robust_window(t2)
    aw = robust_window(atlas_res)

    planes = ["sagittal","coronal","axial"]
    fig, axes = plt.subplots(5,3,figsize=(11,13.5))

    for j, plane in enumerate(planes):
        axid = axis_for_plane(plane)
        center = int(c[axid])
        panel(axes[0,j], t1, mask, plane, center, f"Patient T1c {plane} CENTER", t1w)
        panel(axes[1,j], t2, mask, plane, center, f"Patient T2 {plane} CENTER", t2w)

        for r, mult in zip([2,3,4],[-1,0,1]):
            idx = int(np.clip(center + mult*off[axid], 0, t1.shape[axid]-1))
            label = f"SRI24 unstripped {plane} {mult*OFFSET_MM:+.0f} mm" if mult else f"SRI24 unstripped {plane} CENTER"
            panel(axes[r,j], atlas_res, mask, plane, idx, label, aw)

    world = nib.affines.apply_affine(t1_img.affine, centroid)
    fig.suptitle(
        f"{rec['phase1b3_id']} | {rec['case_id']} | {rec['lesion_id']}\n"
        f"Patient MRI + SRI24 unstripped atlas overlay | canonical RAS+ | "
        f"centroid=({world[0]:.1f},{world[1]:.1f},{world[2]:.1f})",
        fontsize=11
    )
    fig.text(
        .5,.012,
        "Apply LOCKED Phase 1B.3 definition: YES / PROBABLE / NO / UNCERTAIN. "
        "Classify by apparent epicenter, not maximal extension.",
        ha="center", fontsize=9
    )
    fig.tight_layout(rect=[.02,.035,.98,.95])
    pdf.savefig(fig, dpi=160)
    plt.close(fig)

    del t1,t2,seg,cc,mask,coords,atlas_res,atlas_res_img,t1_img,t2_img,seg_img
    gc.collect()


def cover(pdf, n):
    fig = plt.figure(figsize=(11,8.5))
    fig.text(.08,.90,"PCM Phase 1B.3 — Atlas-Assisted Blinded Adjudication",fontsize=18,fontweight="bold")
    txt = (
        f"Cases: {n}\n\n"
        "Read the locked operational definition BEFORE this packet.\n\n"
        "Each case shows:\n"
        "• Patient T1c centered on the selected lesion component\n"
        "• Patient T2 centered on the selected lesion component\n"
        "• SRI24 unstripped anatomy at -6 mm, center, and +6 mm\n"
        "• The same lesion contour projected into the SRI24 standard space\n"
        "• Explicit R/L, A/P, S/I orientation labels\n\n"
        "The packet is randomly renumbered. Previous A-identifiers, prior labels, and "
        "disagreement status are not shown.\n\n"
        "Classification: YES / PROBABLE / NO / UNCERTAIN.\n"
        "Use apparent EPICENTER and the locked exclusion rules."
    )
    fig.text(.08,.80,txt,fontsize=11,va="top",linespacing=1.5)
    fig.text(.08,.08,"Research calibration only — not for clinical diagnosis.",fontsize=9)
    pdf.savefig(fig)
    plt.close(fig)


def command_download(root):
    atlas = ensure_sri24(root)
    print(f"SRI24 atlas ready: {atlas}")


def command_packet(root, min_component_voxels):
    atlas_path = ensure_sri24(root)
    atlas_img, atlas_raw_shape, atlas_selected_volume = load_sri24_structural_3d(atlas_path)

    print(f"Using SRI24 atlas: {atlas_path}")
    print(f"Atlas raw shape: {atlas_raw_shape}")
    if atlas_selected_volume is not None:
        print(
            f"Atlas is 4D; using volume index {atlas_selected_volume} "
            "as the 3D anatomical reference."
        )
    print(
        f"Atlas 3D shape: {atlas_img.shape} | "
        f"orientation: {nib.aff2axcodes(atlas_img.affine)}"
    )

    key, sample, inventory = load_tables(root)
    selected, controls = build_selection(key, sample)
    invmap = inventory.drop_duplicates("case_id").set_index("case_id")

    outdir = root / "derived" / "manual_review" / "phase1b3_atlas_adjudication"
    outdir.mkdir(parents=True, exist_ok=True)
    locked = outdir / "_LOCKED_KEY_DO_NOT_OPEN_BEFORE_BOTH_READS"
    locked.mkdir(parents=True, exist_ok=True)

    pdf_path = outdir / "PCM_PHASE1B3_BLINDED_ATLAS_ADJUDICATION.pdf"
    sheet_path = outdir / "PCM_PHASE1B3_READER_SHEET.csv"
    key_path = locked / "PCM_PHASE1B3_INTERNAL_KEY.csv"
    fail_path = outdir / "PCM_PHASE1B3_FAILURES.csv"

    selected[["phase1b3_id","case_id","lesion_id"]].assign(
        reader_label="", confidence_1_to_5="", anatomic_note=""
    ).to_csv(sheet_path,index=False)

    selected[[
        "phase1b3_id","case_id","lesion_id","adjudication_id","phase1b_review_order","_phase1b3_reason"
    ]].to_csv(key_path,index=False)

    failures = []
    with PdfPages(pdf_path) as pdf:
        cover(pdf,len(selected))
        for i,rec in selected.iterrows():
            try:
                render_case(
                    pdf, rec, invmap.loc[str(rec["case_id"])],
                    atlas_img, min_component_voxels
                )
            except Exception as exc:
                failures.append({
                    "phase1b3_id":rec["phase1b3_id"],
                    "case_id":rec["case_id"],
                    "lesion_id":rec["lesion_id"],
                    "error":repr(exc)
                })
            done=i+1
            print(f"Phase 1B.3: rendered {done}/{len(selected)} | failures={len(failures)}",flush=True)

    pd.DataFrame(failures).to_csv(fail_path,index=False)

    if failures:
        try:
            if pdf_path.exists():
                pdf_path.unlink()
        except Exception:
            pass

        first = failures[0]
        raise RuntimeError(
            f"Phase 1B.3 packet generation FAILED: {len(failures)} case(s) "
            f"could not be rendered. The incomplete PDF was deleted. "
            f"First failure: {first['phase1b3_id']} {first['case_id']} -> "
            f"{first['error']}. See {fail_path}"
        )

    summary = f"""PCM PHASE 1B.3 SUMMARY
========================
Cases selected: {len(selected)}
Prior hard binary disagreements: {len(HARD_A_IDS)}
Masked controls: {len(controls)}
Failures: {len(failures)}
Atlas: {atlas_path}
Atlas raw shape: {atlas_raw_shape}
Atlas structural volume selected: {atlas_selected_volume if atlas_selected_volume is not None else "not applicable (already 3D)"}
Atlas 3D shape: {atlas_img.shape}

Reader PDF:
{pdf_path}

Reader sheet:
{sheet_path}

LOCKED internal key:
{key_path}
"""
    (outdir/"phase1b3_summary.txt").write_text(summary,encoding="utf-8")
    print(summary)


def main():
    ap=argparse.ArgumentParser()
    sub=ap.add_subparsers(dest="cmd",required=True)
    for name in ["download-atlas","make-packet"]:
        p=sub.add_parser(name)
        p.add_argument("--project-root",required=True)
        if name=="make-packet":
            p.add_argument("--min-component-voxels",type=int,default=50)
    args=ap.parse_args()
    root=Path(args.project_root).expanduser().resolve()
    if args.cmd=="download-atlas":
        command_download(root)
    else:
        command_packet(root,args.min_component_voxels)


if __name__=="__main__":
    main()
