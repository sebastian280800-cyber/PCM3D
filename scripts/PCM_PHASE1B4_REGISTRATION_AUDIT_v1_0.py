#!/usr/bin/env python3
"""
PCM_PHASE1B4_REGISTRATION_AUDIT_v1_0.py

Decision-gate audit for BraTS-MEN <-> SRI24 spatial alignment.

This phase does NOT classify tumors.

It compares two hypotheses:
A) AFFINE mapping:
   SRI24 is resampled into each BraTS image using NIfTI world-space affines.
B) INDEX mapping:
   SRI24 is mapped by voxel-grid position, ignoring world-space affine
   differences (direct if shapes match; shape-resized if they do not).

Why both?
BraTS-MEN is reported in SRI24-normalized space, but a normalized image can
retain a header/affine convention that is not identical to the original atlas
package. Phase 1B.3 assumed world-affine equivalence. This audit tests that
assumption explicitly.

Outputs:
- all-1000-case header audit
- per-case registration metrics on the 12 Phase 1B.3 cases
- PDF visual audit comparing affine vs index alignment
- machine-generated decision gate summary

No tumor labels from previous reads are used.
"""

from pathlib import Path
import argparse
import gc
import hashlib
import math
import random
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.processing import resample_from_to
from scipy import ndimage
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


SRI24_STRIPPED_URL = "https://www.nitrc.org/frs/download.php/4499/sri24_anatomy_nifti.zip"
SEED = 20260919
MASK_DICE_MARGIN = 0.02
MIN_ACCEPTABLE_DICE = 0.85


def find_existing(root, candidates):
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
                print(
                    f"\rDownloading stripped SRI24: "
                    f"{done/1e6:.1f}/{total/1e6:.1f} MB",
                    end="", flush=True
                )
            else:
                print(
                    f"\rDownloading stripped SRI24: {done/1e6:.1f} MB",
                    end="", flush=True
                )
    print()


def choose_nifti(files):
    def score(p):
        n = p.name.lower()
        s = 0
        if "anatom" in n:
            s += 20
        if "sri24" in n:
            s += 10
        if "label" in n or "tissue" in n or "mask" in n or "dti" in n:
            s -= 100
        try:
            s += min(p.stat().st_size / (1024**2), 20)
        except Exception:
            pass
        return s
    return max(files, key=score)


def ensure_stripped_sri24(root):
    atlas_root = root / "atlases" / "sri24_stripped"
    atlas_root.mkdir(parents=True, exist_ok=True)

    nii = list(atlas_root.rglob("*.nii")) + list(atlas_root.rglob("*.nii.gz"))
    if nii:
        return choose_nifti(nii)

    zip_path = atlas_root / "sri24_anatomy_nifti.zip"
    if not zip_path.exists():
        print("Official stripped SRI24 atlas not found locally. Downloading...")
        try:
            download_file(SRI24_STRIPPED_URL, zip_path)
        except Exception as exc:
            raise RuntimeError(
                "Automatic download of stripped SRI24 failed. Download "
                "'sri24_anatomy_nifti.zip' manually from the official SRI24 "
                "NITRC file list and place it here:\n"
                f"{atlas_root}\nOriginal error: {exc!r}"
            )

    print("Extracting stripped SRI24...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(atlas_root)

    nii = list(atlas_root.rglob("*.nii")) + list(atlas_root.rglob("*.nii.gz"))
    if not nii:
        raise RuntimeError(f"No NIfTI found after extracting {zip_path}")
    return choose_nifti(nii)


def load_atlas_channels(atlas_path):
    """
    Return canonical 3D channels plus a canonical 3D support mask image.

    SRI24 anatomy can be packaged as a 4D multichannel NIfTI (T1/T2/PD).
    Registration metrics are computed across all channels where appropriate;
    support-mask Dice is channel-independent.
    """
    raw = nib.load(str(atlas_path))
    raw_shape = tuple(raw.shape)

    if raw.ndim == 3:
        arrays = [np.asanyarray(raw.dataobj)]
    elif raw.ndim == 4:
        arrays = [np.asanyarray(raw.dataobj[..., k]) for k in range(raw.shape[3])]
    else:
        raise ValueError(
            f"Unsupported SRI24 anatomy dimensionality: {raw.ndim}D, shape={raw.shape}"
        )

    channels = []
    for k, arr in enumerate(arrays):
        hdr = raw.header.copy()
        hdr.set_data_shape(arr.shape)
        img = nib.Nifti1Image(np.asarray(arr), raw.affine, header=hdr)
        img = nib.as_closest_canonical(img)
        channels.append((k, img))

    # Support mask is union of non-background voxels across channels.
    support_raw = np.zeros(arrays[0].shape, dtype=bool)
    for arr in arrays:
        a = np.asarray(arr)
        finite = np.isfinite(a)
        vals = np.abs(a[finite])
        if vals.size:
            eps = max(float(np.percentile(vals, 0.5)) * 0.05, 1e-8)
        else:
            eps = 1e-8
        support_raw |= finite & (np.abs(a) > eps)

    hdr = raw.header.copy()
    hdr.set_data_shape(support_raw.shape)
    support_img = nib.Nifti1Image(
        support_raw.astype(np.uint8),
        raw.affine,
        header=hdr
    )
    support_img = nib.as_closest_canonical(support_img)

    return channels, support_img, raw_shape


def load_tables(root):
    inv = find_existing(root, [
        Path("derived/inventory/brats_case_inventory.csv"),
        Path("derived/brats_case_inventory.csv"),
    ])
    b3key = root / "derived" / "manual_review" / "phase1b3_atlas_adjudication" / "_LOCKED_KEY_DO_NOT_OPEN_BEFORE_BOTH_READS" / "PCM_PHASE1B3_INTERNAL_KEY.csv"
    sample = root / "derived" / "manual_review" / "phase1b_calibration_review" / "phase1b_calibration_sample.csv"

    for p in (inv, b3key, sample):
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")

    inventory = pd.read_csv(inv)
    key = pd.read_csv(b3key)
    phase1b = pd.read_csv(sample)

    needed_inv = {"case_id", "path_t1c"}
    if not needed_inv.issubset(inventory.columns):
        raise ValueError(f"Inventory missing columns: {sorted(needed_inv - set(inventory.columns))}")

    return inventory, key, phase1b


def affine_fingerprint(affine):
    vals = np.round(np.asarray(affine, dtype=float), 5)
    return hashlib.sha1(vals.tobytes()).hexdigest()[:12]


def header_audit(inventory):
    rows = []
    total = len(inventory)
    for i, rec in inventory.iterrows():
        p = Path(str(rec["path_t1c"]))
        try:
            img = nib.load(str(p))
            can = nib.as_closest_canonical(img)
            rows.append({
                "case_id": str(rec["case_id"]),
                "path_t1c": str(p),
                "original_shape": "x".join(map(str, img.shape)),
                "original_orientation": "".join(nib.aff2axcodes(img.affine)),
                "canonical_shape": "x".join(map(str, can.shape)),
                "canonical_orientation": "".join(nib.aff2axcodes(can.affine)),
                "canonical_zooms": ",".join(f"{x:.4f}" for x in can.header.get_zooms()[:3]),
                "canonical_affine_hash": affine_fingerprint(can.affine),
                "canonical_affine_flat": ",".join(f"{x:.6f}" for x in can.affine.ravel()),
                "error": "",
            })
        except Exception as exc:
            rows.append({
                "case_id": str(rec.get("case_id", "")),
                "path_t1c": str(p),
                "error": repr(exc),
            })
        if (i + 1) % 100 == 0 or i + 1 == total:
            print(f"Header audit: {i+1}/{total}", flush=True)
    return pd.DataFrame(rows)


def resize_to_shape(arr, target_shape, order):
    arr = np.asarray(arr)
    target_shape = tuple(int(x) for x in target_shape)
    if tuple(arr.shape) == target_shape:
        return arr.copy()

    factors = [t / s for t, s in zip(target_shape, arr.shape)]
    out = ndimage.zoom(arr, factors, order=order, mode="nearest", prefilter=(order > 1))

    # Enforce exact target shape in case zoom rounding differs by one voxel.
    result = np.zeros(target_shape, dtype=out.dtype)
    src_slices = []
    dst_slices = []
    for s, t in zip(out.shape, target_shape):
        n = min(s, t)
        src_start = max((s - n) // 2, 0)
        dst_start = max((t - n) // 2, 0)
        src_slices.append(slice(src_start, src_start + n))
        dst_slices.append(slice(dst_start, dst_start + n))
    result[tuple(dst_slices)] = out[tuple(src_slices)]
    return result


def robust_window(arr):
    vals = arr[np.isfinite(arr) & (arr != 0)]
    if vals.size < 100:
        lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    else:
        lo, hi = np.percentile(vals, [1, 99.5])
    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi) or hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def dice(a, b):
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    denom = int(a.sum()) + int(b.sum())
    if denom == 0:
        return np.nan
    return 2.0 * float(np.logical_and(a, b).sum()) / denom


def normalized_mi(x, y, bins=64, max_samples=300000):
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]

    if x.size < 1000:
        return np.nan

    if x.size > max_samples:
        step = int(math.ceil(x.size / max_samples))
        x = x[::step]
        y = y[::step]

    xlo, xhi = np.percentile(x, [1, 99])
    ylo, yhi = np.percentile(y, [1, 99])
    if xhi <= xlo or yhi <= ylo:
        return np.nan

    x = np.clip(x, xlo, xhi)
    y = np.clip(y, ylo, yhi)

    hxy, _, _ = np.histogram2d(x, y, bins=bins)
    pxy = hxy / max(hxy.sum(), 1.0)
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)

    def entropy(p):
        p = p[p > 0]
        return -float(np.sum(p * np.log(p)))

    hx = entropy(px)
    hy = entropy(py)
    hxy_e = entropy(pxy.ravel())
    mi = hx + hy - hxy_e
    denom = hx + hy
    if denom <= 0:
        return np.nan
    return 2.0 * mi / denom


def patient_brain_mask(arr):
    finite = np.isfinite(arr)
    vals = np.abs(arr[finite])
    if vals.size == 0:
        return np.zeros(arr.shape, dtype=bool)
    positive = vals[vals > 0]
    if positive.size == 0:
        return np.zeros(arr.shape, dtype=bool)
    eps = max(float(np.percentile(positive, 0.5)) * 0.05, 1e-8)
    mask = finite & (np.abs(arr) > eps)
    # Fill small internal gaps and remove tiny isolated islands.
    mask = ndimage.binary_closing(mask, iterations=1)
    labels, n = ndimage.label(mask)
    if n > 0:
        sizes = ndimage.sum(mask, labels, range(1, n + 1))
        keep = np.argmax(sizes) + 1
        mask = labels == keep
    return mask


def map_support_affine(support_img, target_img):
    res = resample_from_to(
        support_img,
        (tuple(target_img.shape[:3]), target_img.affine),
        order=0
    )
    return np.asanyarray(res.dataobj) > 0.5


def map_channel_affine(channel_img, target_img):
    res = resample_from_to(
        channel_img,
        (tuple(target_img.shape[:3]), target_img.affine),
        order=1
    )
    return np.asanyarray(res.dataobj).astype(np.float32, copy=False)


def map_support_index(support_img, target_shape):
    arr = np.asanyarray(support_img.dataobj)
    return resize_to_shape(arr, target_shape, order=0) > 0.5


def map_channel_index(channel_img, target_shape):
    arr = np.asanyarray(channel_img.dataobj).astype(np.float32, copy=False)
    return resize_to_shape(arr, target_shape, order=1).astype(np.float32, copy=False)


def lesion_centroid_for_case(rec, phase1b):
    m = phase1b[
        (phase1b["case_id"].astype(str) == str(rec["case_id"])) &
        (phase1b["lesion_id"].astype(str) == str(rec["lesion_id"]))
    ]
    if len(m) != 1:
        raise ValueError(
            f"Expected one Phase1B row for {rec['case_id']} {rec['lesion_id']}; found {len(m)}"
        )
    row = m.iloc[0]
    # Phase1B geometry already contains canonical fractional centroids; for a
    # robust exact center here we use the tumor segmentation component.
    seg_path = Path(str(row["path_seg"]))
    seg_img = nib.as_closest_canonical(nib.load(str(seg_path)))
    seg = np.asanyarray(seg_img.dataobj)
    core = np.isin(seg, [1, 3])
    cc, n = ndimage.label(core, structure=ndimage.generate_binary_structure(3, 2))
    comps = []
    for k in range(1, n + 1):
        nv = int(np.sum(cc == k))
        if nv >= 50:
            comps.append((k, nv))
    comps.sort(key=lambda x: x[1], reverse=True)
    rank = int(row["component_rank_by_core_volume"])
    if rank < 1 or rank > len(comps):
        raise ValueError(f"Component rank {rank} unavailable")
    mask = cc == comps[rank-1][0]
    coords = np.argwhere(mask)
    c = np.round(coords.mean(axis=0)).astype(int)
    del seg, core, cc, mask, coords
    return c


def voxel_map_metrics(atlas_img, patient_img):
    # Map patient voxel indices into atlas voxel coordinates.
    m = np.linalg.inv(atlas_img.affine) @ patient_img.affine
    linear_deviation = float(np.linalg.norm(m[:3, :3] - np.eye(3), ord="fro"))
    translation_vox = m[:3, 3]
    translation_norm = float(np.linalg.norm(translation_vox))

    pc = (np.array(patient_img.shape[:3], float) - 1.0) / 2.0
    ac = (np.array(atlas_img.shape[:3], float) - 1.0) / 2.0
    mapped_pc = (m @ np.r_[pc, 1.0])[:3]
    center_offset = mapped_pc - ac
    center_offset_norm = float(np.linalg.norm(center_offset))

    return m, linear_deviation, translation_norm, center_offset_norm


def evaluate_cases(selected, inventory, phase1b, channels, support_img):
    invmap = inventory.drop_duplicates("case_id").set_index("case_id")
    rows = []
    mapped_cache = {}

    for i, rec in selected.iterrows():
        case_id = str(rec["case_id"])
        invrow = invmap.loc[case_id]
        t1_img = nib.as_closest_canonical(nib.load(str(invrow["path_t1c"])))
        t1 = np.asanyarray(t1_img.dataobj).astype(np.float32, copy=False)
        brain = patient_brain_mask(t1)

        support_aff = map_support_affine(support_img, t1_img)
        support_idx = map_support_index(support_img, t1_img.shape[:3])
        dice_aff = dice(brain, support_aff)
        dice_idx = dice(brain, support_idx)

        m, lin_dev, trans_norm, center_norm = voxel_map_metrics(channels[0][1], t1_img)

        row = {
            "phase1b3_id": str(rec["phase1b3_id"]),
            "case_id": case_id,
            "lesion_id": str(rec["lesion_id"]),
            "patient_shape": "x".join(map(str, t1_img.shape)),
            "patient_zooms": ",".join(f"{x:.4f}" for x in t1_img.header.get_zooms()[:3]),
            "patient_orientation": "".join(nib.aff2axcodes(t1_img.affine)),
            "patient_affine_hash": affine_fingerprint(t1_img.affine),
            "brain_mask_dice_affine": dice_aff,
            "brain_mask_dice_index": dice_idx,
            "dice_delta_index_minus_affine": dice_idx - dice_aff,
            "voxelmap_linear_deviation_from_identity": lin_dev,
            "voxelmap_translation_norm_vox": trans_norm,
            "voxelmap_center_offset_norm_vox": center_norm,
        }

        best_aff = (-np.inf, None)
        best_idx = (-np.inf, None)

        for k, ch_img in channels:
            a_aff = map_channel_affine(ch_img, t1_img)
            a_idx = map_channel_index(ch_img, t1_img.shape[:3])

            mask_aff = brain & np.isfinite(a_aff)
            mask_idx = brain & np.isfinite(a_idx)

            nmi_aff = normalized_mi(t1[mask_aff], a_aff[mask_aff])
            nmi_idx = normalized_mi(t1[mask_idx], a_idx[mask_idx])

            row[f"nmi_affine_channel_{k}"] = nmi_aff
            row[f"nmi_index_channel_{k}"] = nmi_idx

            if np.isfinite(nmi_aff) and nmi_aff > best_aff[0]:
                best_aff = (nmi_aff, k)
            if np.isfinite(nmi_idx) and nmi_idx > best_idx[0]:
                best_idx = (nmi_idx, k)

            del a_aff, a_idx

        row["best_nmi_affine"] = best_aff[0] if best_aff[1] is not None else np.nan
        row["best_channel_affine"] = best_aff[1]
        row["best_nmi_index"] = best_idx[0] if best_idx[1] is not None else np.nan
        row["best_channel_index"] = best_idx[1]
        row["best_nmi_delta_index_minus_affine"] = row["best_nmi_index"] - row["best_nmi_affine"]

        rows.append(row)

        del t1, brain, support_aff, support_idx, t1_img
        gc.collect()

        print(f"Registration metrics: {i+1}/{len(selected)}", flush=True)

    return pd.DataFrame(rows)


def pick_visual_channel(metrics, channels):
    scores = []
    for k, _ in channels:
        cols = []
        for mode in ("affine", "index"):
            col = f"nmi_{mode}_channel_{k}"
            if col in metrics.columns:
                cols.extend(metrics[col].dropna().tolist())
        med = float(np.median(cols)) if cols else -np.inf
        scores.append((med, k))
    scores.sort(reverse=True)
    return scores[0][1]


def extract_plane(arr, plane, idx):
    if plane == "sagittal":
        return arr[idx, :, :].T, ("P","A","I","S")
    if plane == "coronal":
        return arr[:, idx, :].T, ("L","R","I","S")
    if plane == "axial":
        return arr[:, :, idx].T, ("L","R","P","A")
    raise ValueError(plane)


def axis_for_plane(plane):
    return {"sagittal":0, "coronal":1, "axial":2}[plane]


def annotate(ax, labels):
    left,right,bottom,top = labels
    kw = dict(transform=ax.transAxes, fontsize=7, fontweight="bold")
    ax.text(.01,.5,left,ha="left",va="center",**kw)
    ax.text(.99,.5,right,ha="right",va="center",**kw)
    ax.text(.5,.01,bottom,ha="center",va="bottom",**kw)
    ax.text(.5,.99,top,ha="center",va="top",**kw)


def draw_panel(ax, image, plane, idx, title, window, patient_mask=None, lesion_mask=None):
    sl, labels = extract_plane(image, plane, idx)
    ax.imshow(sl, cmap="gray", origin="lower", vmin=window[0], vmax=window[1])

    if patient_mask is not None:
        pm, _ = extract_plane(patient_mask.astype(np.uint8), plane, idx)
        if np.any(pm):
            ax.contour(pm, levels=[0.5], linewidths=0.7)

    if lesion_mask is not None:
        lm, _ = extract_plane(lesion_mask.astype(np.uint8), plane, idx)
        if np.any(lm):
            ax.contour(lm, levels=[0.5], linewidths=1.2)

    annotate(ax, labels)
    ax.set_title(title, fontsize=7.5)
    ax.set_xticks([]); ax.set_yticks([])


def lesion_mask_for_case(rec, phase1b, target_img):
    m = phase1b[
        (phase1b["case_id"].astype(str) == str(rec["case_id"])) &
        (phase1b["lesion_id"].astype(str) == str(rec["lesion_id"]))
    ]
    if len(m) != 1:
        raise ValueError("Cannot map lesion to Phase 1B sample")
    row = m.iloc[0]
    seg_img = nib.as_closest_canonical(nib.load(str(row["path_seg"])))
    seg = np.asanyarray(seg_img.dataobj)
    if seg.shape != target_img.shape:
        raise ValueError(f"Segmentation shape {seg.shape} != T1c shape {target_img.shape}")

    core = np.isin(seg, [1,3])
    cc, n = ndimage.label(core, structure=ndimage.generate_binary_structure(3,2))
    comps = []
    for k in range(1,n+1):
        nv = int(np.sum(cc==k))
        if nv >= 50:
            comps.append((k,nv))
    comps.sort(key=lambda x:x[1], reverse=True)
    rank = int(row["component_rank_by_core_volume"])
    mask = cc == comps[rank-1][0]
    return mask


def visual_pdf(selected, inventory, phase1b, channel_img, support_img, metrics, pdf_path):
    invmap = inventory.drop_duplicates("case_id").set_index("case_id")
    metricmap = metrics.set_index("phase1b3_id")

    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(11,8.5))
        fig.text(.08,.90,"PCM Phase 1B.4 — Registration Audit",fontsize=18,fontweight="bold")
        txt = (
            "This packet does NOT classify tumors.\n\n"
            "Two spatial hypotheses are compared for the same SRI24 stripped atlas:\n"
            "AFFINE = NIfTI world-affine resampling into the BraTS image.\n"
            "INDEX = voxel-grid alignment, ignoring world-affine differences.\n\n"
            "Rows per case:\n"
            "1. Patient T1c\n"
            "2. SRI24 using AFFINE mapping\n"
            "3. SRI24 using INDEX mapping\n"
            "4. AFFINE mapping with patient brain boundary contour\n"
            "5. INDEX mapping with patient brain boundary contour\n\n"
            "The tumor contour is shown only as a spatial locator. "
            "Judge correspondence of brain/skull-base anatomy, ventricles, "
            "brainstem, cerebellum, and overall brain boundaries."
        )
        fig.text(.08,.80,txt,fontsize=11,va="top",linespacing=1.5)
        pdf.savefig(fig)
        plt.close(fig)

        for i, rec in selected.iterrows():
            case_id = str(rec["case_id"])
            bid = str(rec["phase1b3_id"])
            invrow = invmap.loc[case_id]

            t1_img = nib.as_closest_canonical(nib.load(str(invrow["path_t1c"])))
            t1 = np.asanyarray(t1_img.dataobj).astype(np.float32, copy=False)
            brain = patient_brain_mask(t1)
            lesion = lesion_mask_for_case(rec, phase1b, t1_img)
            coords = np.argwhere(lesion)
            c = np.round(coords.mean(axis=0)).astype(int)

            aff = map_channel_affine(channel_img, t1_img)
            idx = map_channel_index(channel_img, t1_img.shape[:3])

            tw = robust_window(t1)
            aw = robust_window(np.r_[aff.ravel()[::16], idx.ravel()[::16]])

            planes = ["sagittal","coronal","axial"]
            fig, axes = plt.subplots(5,3,figsize=(11,12.5))

            for j, plane in enumerate(planes):
                axis = axis_for_plane(plane)
                slidx = int(c[axis])

                draw_panel(
                    axes[0,j], t1, plane, slidx,
                    f"Patient T1c {plane}", tw,
                    lesion_mask=lesion
                )
                draw_panel(
                    axes[1,j], aff, plane, slidx,
                    f"SRI24 AFFINE {plane}", aw,
                    lesion_mask=lesion
                )
                draw_panel(
                    axes[2,j], idx, plane, slidx,
                    f"SRI24 INDEX {plane}", aw,
                    lesion_mask=lesion
                )
                draw_panel(
                    axes[3,j], aff, plane, slidx,
                    f"AFFINE + patient brain boundary {plane}", aw,
                    patient_mask=brain, lesion_mask=lesion
                )
                draw_panel(
                    axes[4,j], idx, plane, slidx,
                    f"INDEX + patient brain boundary {plane}", aw,
                    patient_mask=brain, lesion_mask=lesion
                )

            mr = metricmap.loc[bid]
            fig.suptitle(
                f"{bid} | {case_id} | {rec['lesion_id']}\n"
                f"brain-mask Dice: AFFINE={mr['brain_mask_dice_affine']:.3f} | "
                f"INDEX={mr['brain_mask_dice_index']:.3f}   "
                f"best NMI: AFFINE={mr['best_nmi_affine']:.3f} | "
                f"INDEX={mr['best_nmi_index']:.3f}",
                fontsize=10.5
            )
            fig.tight_layout(rect=[.02,.02,.98,.95])
            pdf.savefig(fig,dpi=160)
            plt.close(fig)

            del t1, brain, lesion, coords, aff, idx, t1_img
            gc.collect()
            print(f"Visual audit: {i+1}/{len(selected)}", flush=True)


def summarize(header_df, metrics, atlas_path, channels, support_img):
    ok_headers = header_df[header_df["error"].fillna("") == ""].copy()
    n = len(ok_headers)

    shapes = ok_headers["canonical_shape"].value_counts().to_dict()
    zooms = ok_headers["canonical_zooms"].value_counts().to_dict()
    orients = ok_headers["canonical_orientation"].value_counts().to_dict()
    affines = ok_headers["canonical_affine_hash"].value_counts().to_dict()

    med_aff = float(metrics["brain_mask_dice_affine"].median())
    med_idx = float(metrics["brain_mask_dice_index"].median())
    med_nmi_aff = float(metrics["best_nmi_affine"].median())
    med_nmi_idx = float(metrics["best_nmi_index"].median())

    if max(med_aff, med_idx) < MIN_ACCEPTABLE_DICE:
        gate = "ALIGNMENT_UNRESOLVED"
        explanation = (
            "Neither mapping achieved the prespecified median brain-mask Dice "
            f"threshold of {MIN_ACCEPTABLE_DICE:.2f}. Do not use atlas overlays "
            "for anatomical adjudication yet."
        )
    elif med_idx >= med_aff + MASK_DICE_MARGIN:
        gate = "INDEX_GRID_PREFERRED"
        explanation = (
            "Voxel-index mapping outperformed NIfTI affine mapping by at least "
            f"{MASK_DICE_MARGIN:.2f} median Dice. This supports a header/grid "
            "convention mismatch: BraTS appears normalized in voxel space but "
            "not world-affine-equivalent to the downloaded SRI24 package."
        )
    elif med_aff >= med_idx + MASK_DICE_MARGIN:
        gate = "AFFINE_MAPPING_PREFERRED"
        explanation = (
            "World-affine resampling outperformed voxel-index mapping by at "
            f"least {MASK_DICE_MARGIN:.2f} median Dice."
        )
    else:
        gate = "AFFINE_AND_INDEX_SIMILAR"
        explanation = (
            "Affine and index mappings are too similar by the prespecified Dice "
            "margin to identify a clear winner. Use the visual audit and header "
            "metrics before proceeding."
        )

    lines = [
        "PCM PHASE 1B.4 — REGISTRATION DECISION GATE",
        "============================================",
        "",
        f"Header audit cases successfully read: {n}/{len(header_df)}",
        f"Unique canonical shapes: {len(shapes)} -> {shapes}",
        f"Unique canonical voxel-size patterns: {len(zooms)} -> {zooms}",
        f"Unique canonical orientations: {len(orients)} -> {orients}",
        f"Unique canonical affine hashes: {len(affines)}",
        "",
        f"SRI24 stripped source: {atlas_path}",
        f"SRI24 structural channels detected: {len(channels)}",
        f"SRI24 canonical shape: {channels[0][1].shape}",
        f"SRI24 canonical zooms: {channels[0][1].header.get_zooms()[:3]}",
        f"SRI24 canonical orientation: {''.join(nib.aff2axcodes(channels[0][1].affine))}",
        "",
        f"Phase 1B.3 cases audited: {len(metrics)}",
        f"Median brain-mask Dice — AFFINE: {med_aff:.4f}",
        f"Median brain-mask Dice — INDEX:  {med_idx:.4f}",
        f"Median best-channel NMI — AFFINE: {med_nmi_aff:.4f}",
        f"Median best-channel NMI — INDEX:  {med_nmi_idx:.4f}",
        "",
        f"DECISION GATE: {gate}",
        explanation,
        "",
        "Interpretation rule:",
        "- This gate evaluates atlas-to-BraTS spatial correspondence only.",
        "- It does NOT validate petroclival classification.",
        "- If alignment is unresolved, stop atlas-assisted adjudication.",
        "- If one mapping is clearly preferred, regenerate the 12-case packet",
        "  with that mapping before making any further anatomical labels.",
    ]
    return "\n".join(lines) + "\n", gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    args = ap.parse_args()
    root = Path(args.project_root).expanduser().resolve()

    inventory, key, phase1b = load_tables(root)
    atlas_path = ensure_stripped_sri24(root)
    channels, support_img, raw_shape = load_atlas_channels(atlas_path)

    print(f"SRI24 stripped atlas: {atlas_path}")
    print(f"Raw atlas shape: {raw_shape}")
    print(f"Canonical 3D channels detected: {len(channels)}")
    for k, img in channels:
        print(
            f"  channel {k}: shape={img.shape}, "
            f"zooms={img.header.get_zooms()[:3]}, "
            f"orientation={nib.aff2axcodes(img.affine)}"
        )

    outdir = root / "derived" / "registration_audit" / "phase1b4"
    outdir.mkdir(parents=True, exist_ok=True)

    header_df = header_audit(inventory)
    header_csv = outdir / "brats_header_audit_all_cases.csv"
    header_df.to_csv(header_csv, index=False)

    # Keep the same B01-B12 identities from Phase 1B.3, but labels are never loaded.
    selected = key[["phase1b3_id","case_id","lesion_id"]].copy()
    selected = selected.sort_values("phase1b3_id").reset_index(drop=True)

    metrics = evaluate_cases(selected, inventory, phase1b, channels, support_img)
    metrics_csv = outdir / "registration_metrics_B01_B12.csv"
    metrics.to_csv(metrics_csv, index=False)

    visual_channel = pick_visual_channel(metrics, channels)
    ch_map = {k: img for k, img in channels}
    visual_img = ch_map[visual_channel]

    pdf_path = outdir / "PCM_PHASE1B4_REGISTRATION_AUDIT.pdf"
    visual_pdf(
        selected, inventory, phase1b,
        visual_img, support_img, metrics, pdf_path
    )

    summary, gate = summarize(
        header_df, metrics, atlas_path, channels, support_img
    )
    summary += f"\nVisual SRI24 channel selected by median NMI: {visual_channel}\n"
    summary += f"Audit PDF: {pdf_path}\n"
    summary += f"Metrics CSV: {metrics_csv}\n"
    summary += f"Header CSV: {header_csv}\n"

    summary_path = outdir / "phase1b4_registration_summary.txt"
    summary_path.write_text(summary, encoding="utf-8")

    print()
    print(summary)


if __name__ == "__main__":
    main()
