#!/usr/bin/env python3
"""
PCM_PHASE1C_OBJECTIVE_COHORT_v1_5.py

Objective cohort construction for the PCM project.

This phase intentionally does NOT classify "true petroclival meningioma" and does
NOT use any manual YES/PROBABLE/NO labels from Phase 1B.

Instead, it defines an objective:
    UPPER VENTRAL BRAINSTEM / PETROCLIVAL-REGION PHENOTYPE

using the SRI24 LPBA40 brainstem (label 182) as an anatomical anchor and deriving
an objective pontine surrogate from the widest cross-sectional brainstem segment.

The Phase 1B.4 registration gate established that all 1,000 BraTS-MEN cases and
SRI24 share the same 240x240x155, 1-mm, RAS grid. Label maps are nevertheless
resampled with nearest-neighbor interpolation to the BraTS reference grid as a
fail-safe.

Primary cohort rule
-------------------
A lesion enters the PRIMARY objective cohort when:
  1) its centroid is inside the STRICT ventral-peripontine ROI, AND
  2) at least 10% of tumor-core voxels overlap the STRICT ROI.

Sensitivity cohort rule
-----------------------
A lesion enters the EXTENDED sensitivity cohort when:
  1) it meets the PRIMARY rule, OR
  2) its centroid is inside the EXTENDED ROI, OR
  3) at least 10% of tumor-core voxels overlap the EXTENDED ROI.

The ROI dimensions are derived from the measured SRI24 pons dimensions rather
than fixed atlas voxel coordinates.

No inference of dural attachment, cranial-nerve relationship, or operative
origin is made.
"""

from pathlib import Path
import argparse
import gc
import json
import math
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.processing import resample_from_to
from scipy import ndimage
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


SRI24_LABELS_URL = "https://www.nitrc.org/frs/download.php/4508/sri24_labels_nifti.zip"
SRI24_TZO_FALLBACK_URL = "https://raw.githubusercontent.com/neuroconductor/sri24/master/inst/extdata/tzo116plus.nii.gz"
SRI24_LPBA40_FALLBACK_URL = "https://raw.githubusercontent.com/neuroconductor/sri24/master/inst/extdata/lpba40.nii.gz"
LPBA40_BRAINSTEM_LABEL = 182
LPBA40_CEREBELLUM_LABEL = 181
PONTINE_PEAK_AREA_FRACTION = 0.60
MIN_COMPONENT_VOXELS = 50
PRIMARY_MIN_OVERLAP = 0.10
EXTENDED_MIN_OVERLAP = 0.10
CORRIDOR_MODEL_MIN_VOLUME_CM3 = 0.50
QC_PRIMARY_N = 12
QC_EXTENDED_ONLY_N = 6
QC_NEAR_NEGATIVE_N = 6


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
                    f"\rDownloading SRI24 labels: "
                    f"{done/1e6:.2f}/{total/1e6:.2f} MB",
                    end="", flush=True
                )
            else:
                print(
                    f"\rDownloading SRI24 labels: {done/1e6:.2f} MB",
                    end="", flush=True
                )
    print()


def _label_arrays(path):
    """
    Return a normalized 3D label image plus scaled and raw/unscaled arrays.

    SRI24 label files may be stored as (240,240,155,1). That is a 3D label
    volume with a singleton trailing dimension, not a true multivolume image.
    v1.4 safely squeezes ONLY that final singleton axis.
    """
    src_img = nib.load(str(path))

    scaled = np.asanyarray(src_img.dataobj)
    try:
        raw = np.asanyarray(src_img.dataobj.get_unscaled())
    except Exception:
        raw = scaled

    if src_img.ndim == 4 and src_img.shape[3] == 1:
        scaled = scaled[..., 0]
        raw = raw[..., 0]

        hdr = src_img.header.copy()
        hdr.set_data_shape(scaled.shape)

        # Use RAW values for the normalized image container. The actual choice
        # between raw/scaled representations is still made downstream.
        img = nib.Nifti1Image(
            np.asarray(raw),
            src_img.affine,
            header=hdr
        )
    elif src_img.ndim == 3:
        img = src_img
    else:
        raise ValueError(
            f"Unsupported label image dimensionality: "
            f"shape={src_img.shape}. Expected 3D or 4D with trailing singleton."
        )

    return img, scaled, raw


def _count_label(arr, label_value):
    finite = np.asarray(arr)[np.isfinite(arr)]
    if finite.size == 0:
        return 0, None, None, 0
    rounded = np.rint(finite).astype(np.int64)
    return (
        int(np.sum(rounded == int(label_value))),
        float(np.min(finite)),
        float(np.max(finite)),
        int(np.unique(rounded).size),
    )


def _inspect_label_file(path):
    img, scaled, raw = _label_arrays(path)

    if img.ndim != 3:
        return {
            "path": str(path),
            "shape": tuple(img.shape),
            "ndim": img.ndim,
            "dtype": str(img.get_data_dtype()),
            "scaled_brainstem_voxels": 0,
            "raw_brainstem_voxels": 0,
            "preferred_representation": None,
            "error": "not 3D",
        }

    sb, smin, smax, su = _count_label(scaled, LPBA40_BRAINSTEM_LABEL)
    rb, rmin, rmax, ru = _count_label(raw, LPBA40_BRAINSTEM_LABEL)

    # Cerebellum 181 is a useful second signature of the LPBA40 map.
    sc, _, _, _ = _count_label(scaled, LPBA40_CEREBELLUM_LABEL)
    rc, _, _, _ = _count_label(raw, LPBA40_CEREBELLUM_LABEL)

    preferred = None
    if rb > 0:
        preferred = "raw"
    elif sb > 0:
        preferred = "scaled"

    slope = img.header.get("scl_slope", np.nan)
    inter = img.header.get("scl_inter", np.nan)
    try:
        slope = float(slope)
    except Exception:
        slope = np.nan
    try:
        inter = float(inter)
    except Exception:
        inter = np.nan

    return {
        "path": str(path),
        "shape": tuple(img.shape),
        "ndim": img.ndim,
        "dtype": str(img.get_data_dtype()),
        "scl_slope": slope,
        "scl_inter": inter,
        "scaled_min": smin,
        "scaled_max": smax,
        "scaled_unique_count": su,
        "scaled_brainstem_voxels": sb,
        "scaled_cerebellum_voxels": sc,
        "raw_min": rmin,
        "raw_max": rmax,
        "raw_unique_count": ru,
        "raw_brainstem_voxels": rb,
        "raw_cerebellum_voxels": rc,
        "preferred_representation": preferred,
        "error": "",
    }


def _sanitize_lpba40(source_path, output_path, representation):
    img, scaled, raw = _label_arrays(source_path)
    arr = raw if representation == "raw" else scaled
    arr = np.rint(arr).astype(np.int32)

    nbs = int(np.sum(arr == LPBA40_BRAINSTEM_LABEL))
    if nbs <= 0:
        raise RuntimeError(
            f"Refusing to sanitize {source_path}: label "
            f"{LPBA40_BRAINSTEM_LABEL} (LPBA40 brainstem) is absent."
        )

    hdr = img.header.copy()
    hdr.set_data_dtype(np.int32)
    hdr.set_data_shape(arr.shape)
    clean = nib.Nifti1Image(arr, img.affine, header=hdr)
    clean.header["scl_slope"] = 1.0
    clean.header["scl_inter"] = 0.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(clean, str(output_path))

    check = nib.load(str(output_path))
    check_arr = np.rint(np.asanyarray(check.dataobj)).astype(np.int32)
    check_bs = int(np.sum(check_arr == LPBA40_BRAINSTEM_LABEL))
    if check_bs <= 0:
        raise RuntimeError(
            f"Sanitized LPBA40 verification failed: {output_path}"
        )

    print(
        f"Sanitized LPBA40 map written: {output_path} "
        f"(brainstem-182 voxels={check_bs})"
    )
    return output_path


def ensure_sri24_labels(root):
    """
    Resolve a validated SRI24 LPBA40 label image.

    We intentionally no longer depend on TZO pons labels 591-607. The public
    SRI24 documentation and historical tracker show that TZO's extended LUT
    and distributed label image can be inconsistent. Instead we use the
    LPBA40 segmentation included in SRI24, where label 182 is brainstem and
    181 is cerebellum, then derive a pontine surrogate objectively from the
    widest cross-sectional portion of the brainstem.
    """
    atlas_root = root / "atlases" / "sri24_labels"
    atlas_root.mkdir(parents=True, exist_ok=True)

    sanitized = atlas_root / "lpba40_DISCRETE_SANITIZED.nii.gz"

    if sanitized.exists():
        d = _inspect_label_file(sanitized)
        if max(
            d.get("raw_brainstem_voxels", 0),
            d.get("scaled_brainstem_voxels", 0)
        ) > 0:
            print(f"Reusing validated LPBA40 map: {sanitized}")
            return sanitized

    niis = list(atlas_root.rglob("*.nii")) + list(atlas_root.rglob("*.nii.gz"))
    niis = [
        p for p in niis
        if p.name != sanitized.name
    ]

    if not niis:
        zip_path = atlas_root / "sri24_labels_nifti.zip"
        if not zip_path.exists():
            print("SRI24 labels not found locally. Downloading official labels package...")
            download_file(SRI24_LABELS_URL, zip_path)

        print("Extracting SRI24 labels...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(atlas_root)

        niis = list(atlas_root.rglob("*.nii")) + list(atlas_root.rglob("*.nii.gz"))
        niis = [p for p in niis if p.name != sanitized.name]

    def inspect(paths):
        valid = []
        ordered = sorted(
            paths,
            key=lambda p: ("lpba40" in p.name.lower(), p.name.lower()),
            reverse=True
        )
        print(f"Inspecting {len(ordered)} candidate label NIfTI file(s) for LPBA40 brainstem label 182:")
        for p in ordered:
            try:
                d = _inspect_label_file(p)
                print(
                    f"  {p.name}: shape={d.get('shape')} dtype={d.get('dtype')} | "
                    f"SCALED range=({d.get('scaled_min')},{d.get('scaled_max')}) "
                    f"brainstem182={d.get('scaled_brainstem_voxels')} "
                    f"cerebellum181={d.get('scaled_cerebellum_voxels')} | "
                    f"RAW range=({d.get('raw_min')},{d.get('raw_max')}) "
                    f"brainstem182={d.get('raw_brainstem_voxels')} "
                    f"cerebellum181={d.get('raw_cerebellum_voxels')}"
                )
                rep = d.get("preferred_representation")
                if rep is not None:
                    nbs = (
                        d["raw_brainstem_voxels"]
                        if rep == "raw"
                        else d["scaled_brainstem_voxels"]
                    )
                    nc = (
                        d["raw_cerebellum_voxels"]
                        if rep == "raw"
                        else d["scaled_cerebellum_voxels"]
                    )
                    valid.append((
                        "lpba40" in p.name.lower(),
                        int(nbs),
                        int(nc),
                        p,
                        rep,
                    ))
            except Exception as exc:
                print(f"  {p.name}: inspection FAILED -> {exc!r}")
        return valid

    valid = inspect(niis)

    if not valid:
        fallback = atlas_root / "lpba40_neuroconductor.nii.gz"
        if not fallback.exists():
            print("No local LPBA40 brainstem map validated; downloading exact public lpba40.nii.gz fallback...")
            download_file(SRI24_LPBA40_FALLBACK_URL, fallback)
        valid = inspect([fallback])

    if not valid:
        raise RuntimeError(
            "No SRI24 label map containing LPBA40 brainstem label 182 "
            "could be validated. Phase 1C is stopping before ROI creation."
        )

    # Prefer an explicit lpba40 filename and maps that also contain cerebellum 181.
    valid.sort(
        key=lambda x: (x[0], x[2] > 0, x[1]),
        reverse=True
    )
    _, nbs, nc, source, rep = valid[0]

    print(
        f"Validated LPBA40 source: {source}\n"
        f"Using {rep.upper()} discrete IDs | "
        f"brainstem182={nbs} | cerebellum181={nc}"
    )

    return _sanitize_lpba40(source, sanitized, rep)


def find_sri24_anatomy(root):
    atlas_root = root / "atlases" / "sri24_stripped"
    niis = list(atlas_root.rglob("*.nii")) + list(atlas_root.rglob("*.nii.gz"))
    if not niis:
        return None

    # Prefer the exact file previously selected by Phase 1B.4 if available.
    late = [p for p in niis if p.name.lower() == "late.nii" or p.name.lower() == "late.nii.gz"]
    if late:
        return late[0]

    def score(p):
        n = p.name.lower()
        s = 0
        if "late" in n:
            s += 30
        if "anatom" in n or "sri24" in n:
            s += 10
        if "label" in n or "mask" in n:
            s -= 100
        return s
    return max(niis, key=score)


def load_inputs(root):
    inventory_csv = find_existing(root, [
        Path("derived/inventory/brats_case_inventory.csv"),
        Path("derived/brats_case_inventory.csv"),
    ])
    geometry_csv = find_existing(root, [
        Path("derived/geometry/brats_lesion_geometry.csv"),
        Path("derived/brats_lesion_geometry.csv"),
    ])
    reg_summary = find_existing(root, [
        Path("derived/registration_audit/phase1b4/phase1b4_registration_summary.txt")
    ])

    if inventory_csv is None:
        raise FileNotFoundError("Could not locate brats_case_inventory.csv")
    if geometry_csv is None:
        raise FileNotFoundError("Could not locate brats_lesion_geometry.csv")

    inventory = pd.read_csv(inventory_csv)
    geometry = pd.read_csv(geometry_csv)

    required_inv = {"case_id", "path_t1c", "path_seg"}
    required_geo = {
        "case_id", "lesion_id", "component_rank_by_core_volume",
        "core_volume_cm3"
    }

    mi = sorted(required_inv - set(inventory.columns))
    mg = sorted(required_geo - set(geometry.columns))
    if mi:
        raise ValueError(f"Inventory missing required columns: {mi}")
    if mg:
        raise ValueError(f"Geometry table missing required columns: {mg}")

    if reg_summary:
        txt = reg_summary.read_text(encoding="utf-8", errors="replace")
        if "Unique canonical shapes: 1" not in txt or "Unique canonical affine hashes: 1" not in txt:
            raise RuntimeError(
                "Phase 1B.4 registration audit does not show a uniform BraTS grid. "
                "Phase 1C requires a resolved registration gate."
            )

    return inventory, geometry, inventory_csv, geometry_csv, reg_summary


def sorted_core_components(seg, min_component_voxels=MIN_COMPONENT_VOXELS):
    core = np.isin(seg, [1, 3])
    cc, n = ndimage.label(
        core,
        structure=ndimage.generate_binary_structure(3, 2)
    )
    comps = []
    for k in range(1, n + 1):
        nv = int(np.sum(cc == k))
        if nv >= min_component_voxels:
            comps.append((k, nv))
    comps.sort(key=lambda x: x[1], reverse=True)
    return cc, comps


def prepare_brainstem_and_rois(label_path, reference_img):
    """
    Build a reproducible ventral upper-brainstem ROI.

    Anchor source:
      SRI24 LPBA40 brainstem label = 182.

    Pontine surrogate:
      The contiguous superior-inferior block around the peak brainstem
      cross-sectional area where smoothed area remains >= 60% of peak.
      This captures the characteristic pontine bulge without asserting an
      exact histologic pons segmentation.

    The final phenotype is therefore named:
      UPPER VENTRAL BRAINSTEM / PETROCLIVAL-REGION PHENOTYPE.
    """
    lab_img = nib.as_closest_canonical(nib.load(str(label_path)))
    lab_res = resample_from_to(
        lab_img,
        (tuple(reference_img.shape[:3]), reference_img.affine),
        order=0
    )

    labels = np.rint(np.asanyarray(lab_res.dataobj)).astype(np.int32)
    brainstem = labels == LPBA40_BRAINSTEM_LABEL

    if int(brainstem.sum()) < 500:
        raise RuntimeError(
            f"Resampled LPBA40 brainstem mask is unexpectedly small: "
            f"{int(brainstem.sum())} voxels"
        )

    zooms = np.array(reference_img.header.get_zooms()[:3], dtype=float)

    bs_coords = np.argwhere(brainstem)
    bs_mins = bs_coords.min(axis=0)
    bs_maxs = bs_coords.max(axis=0)
    bs_dims_vox = bs_maxs - bs_mins + 1
    bs_dims_mm = bs_dims_vox * zooms

    # Cross-sectional area along the superior-inferior (RAS axis 2) direction.
    area_vox = brainstem.sum(axis=(0, 1)).astype(float)
    area_smooth = ndimage.gaussian_filter1d(area_vox, sigma=1.0)

    # Restrict peak search to slices where brainstem exists.
    valid_z = np.where(area_vox > 0)[0]
    if valid_z.size == 0:
        raise RuntimeError("LPBA40 brainstem mask has no occupied SI slices.")

    z_peak = int(valid_z[np.argmax(area_smooth[valid_z])])
    peak_area = float(area_smooth[z_peak])
    threshold = PONTINE_PEAK_AREA_FRACTION * peak_area

    eligible = area_smooth >= threshold

    # Contiguous thresholded segment containing the peak.
    z_lo = z_peak
    while z_lo - 1 >= 0 and eligible[z_lo - 1] and area_vox[z_lo - 1] > 0:
        z_lo -= 1
    z_hi = z_peak
    while z_hi + 1 < brainstem.shape[2] and eligible[z_hi + 1] and area_vox[z_hi + 1] > 0:
        z_hi += 1

    # Stabilize against an implausibly tiny or huge threshold block.
    bs_si_vox = int(bs_maxs[2] - bs_mins[2] + 1)
    min_len = max(5, int(round(0.20 * bs_si_vox)))
    max_len = max(min_len, int(round(0.55 * bs_si_vox)))
    current_len = z_hi - z_lo + 1

    if current_len < min_len:
        half = min_len // 2
        z_lo = max(int(bs_mins[2]), z_peak - half)
        z_hi = min(int(bs_maxs[2]), z_lo + min_len - 1)
        z_lo = max(int(bs_mins[2]), z_hi - min_len + 1)
    elif current_len > max_len:
        half = max_len // 2
        z_lo = max(int(bs_mins[2]), z_peak - half)
        z_hi = min(int(bs_maxs[2]), z_lo + max_len - 1)
        z_lo = max(int(bs_mins[2]), z_hi - max_len + 1)

    pontine = brainstem.copy()
    zmask = np.zeros(brainstem.shape[2], dtype=bool)
    zmask[z_lo:z_hi + 1] = True
    pontine &= zmask[np.newaxis, np.newaxis, :]

    if int(pontine.sum()) < 100:
        raise RuntimeError(
            f"Derived pontine surrogate is unexpectedly small: "
            f"{int(pontine.sum())} voxels"
        )

    p_coords = np.argwhere(pontine)
    p_mins = p_coords.min(axis=0)
    p_maxs = p_coords.max(axis=0)
    p_center = p_coords.mean(axis=0)
    p_dims_vox = p_maxs - p_mins + 1
    p_dims_mm = p_dims_vox * zooms
    p_lr_mm, p_ap_mm, p_si_mm = [float(x) for x in p_dims_mm]

    dist_to_pontine = ndimage.distance_transform_edt(
        ~pontine,
        sampling=zooms
    )

    grid = np.indices(brainstem.shape, dtype=np.float32)
    x_mm = (grid[0] - p_center[0]) * zooms[0]
    y_mm = (grid[1] - p_center[1]) * zooms[1]
    z_mm = (grid[2] - p_center[2]) * zooms[2]

    strict_radius_mm = 0.75 * p_lr_mm
    extended_radius_mm = 1.00 * p_lr_mm

    # Focus strict ROI on ventral + upper pontine/peripontine space.
    strict_z_low_mm = -0.25 * p_si_mm
    strict_z_high_mm = 1.00 * p_si_mm

    extended_z_low_mm = -0.50 * p_si_mm
    extended_z_high_mm = 1.50 * p_si_mm

    strict_lateral_limit_mm = 0.50 * p_lr_mm + 0.75 * p_lr_mm
    extended_lateral_limit_mm = 0.50 * p_lr_mm + 1.25 * p_lr_mm

    extended_posterior_tolerance_mm = 0.25 * p_ap_mm

    # Exclude the entire brainstem itself from the access-space ROI.
    strict = (
        (~brainstem)
        & (dist_to_pontine <= strict_radius_mm)
        & (y_mm >= 0.0)
        & (z_mm >= strict_z_low_mm)
        & (z_mm <= strict_z_high_mm)
        & (np.abs(x_mm) <= strict_lateral_limit_mm)
    )

    extended = (
        (~brainstem)
        & (dist_to_pontine <= extended_radius_mm)
        & (y_mm >= -extended_posterior_tolerance_mm)
        & (z_mm >= extended_z_low_mm)
        & (z_mm <= extended_z_high_mm)
        & (np.abs(x_mm) <= extended_lateral_limit_mm)
    )
    extended |= strict

    params = {
        "anchor_atlas": "SRI24 LPBA40",
        "brainstem_label": int(LPBA40_BRAINSTEM_LABEL),
        "brainstem_voxels": int(brainstem.sum()),
        "brainstem_bbox_min_vox_RAS": [int(x) for x in bs_mins],
        "brainstem_bbox_max_vox_RAS": [int(x) for x in bs_maxs],
        "brainstem_dimensions_mm_LR_AP_SI": [float(x) for x in bs_dims_mm],
        "pontine_surrogate_method": (
            "contiguous SI block around maximum LPBA40-brainstem cross-sectional "
            f"area with threshold {PONTINE_PEAK_AREA_FRACTION:.2f} of peak, "
            "with 20%-55% brainstem-SI thickness stabilization"
        ),
        "pontine_peak_slice_S_vox": int(z_peak),
        "pontine_peak_smoothed_area_vox": peak_area,
        "pontine_slice_threshold_fraction": float(PONTINE_PEAK_AREA_FRACTION),
        "pontine_surrogate_z_min_vox": int(z_lo),
        "pontine_surrogate_z_max_vox": int(z_hi),
        "pontine_surrogate_voxels": int(pontine.sum()),
        "pontine_surrogate_bbox_min_vox_RAS": [int(x) for x in p_mins],
        "pontine_surrogate_bbox_max_vox_RAS": [int(x) for x in p_maxs],
        "pontine_surrogate_center_vox_RAS": [float(x) for x in p_center],
        "pontine_surrogate_dimensions_mm_LR_AP_SI": [
            p_lr_mm, p_ap_mm, p_si_mm
        ],
        "strict_radius_mm": strict_radius_mm,
        "extended_radius_mm": extended_radius_mm,
        "strict_z_low_relative_to_pontine_center_mm": strict_z_low_mm,
        "strict_z_high_relative_to_pontine_center_mm": strict_z_high_mm,
        "extended_z_low_relative_to_pontine_center_mm": extended_z_low_mm,
        "extended_z_high_relative_to_pontine_center_mm": extended_z_high_mm,
        "strict_lateral_limit_mm": strict_lateral_limit_mm,
        "extended_lateral_limit_mm": extended_lateral_limit_mm,
        "extended_posterior_tolerance_mm": extended_posterior_tolerance_mm,
        "primary_min_overlap_fraction": PRIMARY_MIN_OVERLAP,
        "extended_min_overlap_fraction": EXTENDED_MIN_OVERLAP,
        "corridor_model_min_volume_cm3": CORRIDOR_MODEL_MIN_VOLUME_CM3,
        "definition": (
            "Objective upper ventral brainstem / petroclival-region spatial "
            "phenotype. The pontine anchor is an atlas-derived geometric "
            "surrogate, not a claim of exact pons histologic segmentation or "
            "dural origin."
        ),
    }

    return (
        labels,
        brainstem,
        pontine,
        strict,
        extended,
        dist_to_pontine,
        params,
    )


def save_mask(mask, reference_img, path):
    img = nib.Nifti1Image(
        mask.astype(np.uint8),
        reference_img.affine,
        header=reference_img.header.copy()
    )
    img.set_data_dtype(np.uint8)
    nib.save(img, str(path))


def lesion_features(
    mask,
    strict,
    extended,
    pontine,
    dist_to_pontine,
    params,
    reference_img,
):
    coords = np.argwhere(mask)
    if coords.size == 0:
        raise ValueError("Empty component mask")

    nvox = int(mask.sum())
    centroid = coords.mean(axis=0)
    cidx = np.clip(
        np.round(centroid).astype(int),
        0,
        np.array(mask.shape) - 1
    )

    strict_overlap = int(np.logical_and(mask, strict).sum())
    extended_overlap = int(np.logical_and(mask, extended).sum())
    anchor_overlap = int(np.logical_and(mask, pontine).sum())

    strict_frac = strict_overlap / nvox
    extended_frac = extended_overlap / nvox
    anchor_frac = anchor_overlap / nvox

    min_anchor_dist = float(np.min(dist_to_pontine[mask]))
    mean_anchor_dist = float(np.mean(dist_to_pontine[mask]))

    zooms = np.array(reference_img.header.get_zooms()[:3], dtype=float)
    anchor_center = np.array(
        params["pontine_surrogate_center_vox_RAS"],
        dtype=float
    )
    delta_mm = (centroid - anchor_center) * zooms

    centroid_world = nib.affines.apply_affine(
        reference_img.affine,
        centroid
    )

    strict_centroid = bool(strict[tuple(cidx)])
    extended_centroid = bool(extended[tuple(cidx)])

    primary = bool(
        strict_centroid
        and strict_frac >= PRIMARY_MIN_OVERLAP
    )

    extended_member = bool(
        primary
        or extended_centroid
        or extended_frac >= EXTENDED_MIN_OVERLAP
    )

    return {
        "component_voxels_reconstructed": nvox,
        "centroid_vox_R": float(centroid[0]),
        "centroid_vox_A": float(centroid[1]),
        "centroid_vox_S": float(centroid[2]),
        "centroid_world_R_mm": float(centroid_world[0]),
        "centroid_world_A_mm": float(centroid_world[1]),
        "centroid_world_S_mm": float(centroid_world[2]),
        "centroid_relative_to_pontine_anchor_R_mm": float(delta_mm[0]),
        "centroid_relative_to_pontine_anchor_A_mm": float(delta_mm[1]),
        "centroid_relative_to_pontine_anchor_S_mm": float(delta_mm[2]),
        "abs_centroid_lateral_offset_from_pontine_anchor_mm": float(abs(delta_mm[0])),
        "min_distance_to_pontine_anchor_mm": min_anchor_dist,
        "mean_distance_to_pontine_anchor_mm": mean_anchor_dist,
        "pontine_anchor_overlap_fraction": anchor_frac,
        "strict_roi_overlap_voxels": strict_overlap,
        "strict_roi_overlap_fraction": strict_frac,
        "extended_roi_overlap_voxels": extended_overlap,
        "extended_roi_overlap_fraction": extended_frac,
        "centroid_inside_strict_roi": strict_centroid,
        "centroid_inside_extended_roi": extended_centroid,
        "primary_objective_cohort": primary,
        "extended_sensitivity_cohort": extended_member,
    }


def run_features(inventory, geometry, reference_img, pontine, strict, extended, dist_to_pontine, params):
    invmap = inventory.drop_duplicates("case_id").set_index("case_id")
    rows = []
    failures = []

    grouped = list(geometry.groupby("case_id", sort=False))
    total_cases = len(grouped)

    for ci, (case_raw, casegeo) in enumerate(grouped, start=1):
        case_id = str(case_raw)

        if case_id not in invmap.index:
            for _, rec in casegeo.iterrows():
                failures.append({
                    "case_id": case_id,
                    "lesion_id": rec.get("lesion_id", ""),
                    "error": "case_id missing from inventory",
                })
            continue

        invrow = invmap.loc[case_id]
        try:
            seg_img = nib.as_closest_canonical(nib.load(str(invrow["path_seg"])))
            seg = np.asanyarray(seg_img.dataobj)

            if seg.shape != reference_img.shape:
                raise ValueError(
                    f"Segmentation shape {seg.shape} != reference {reference_img.shape}"
                )

            cc, comps = sorted_core_components(seg)

            for _, rec in casegeo.iterrows():
                lesion_id = str(rec["lesion_id"])
                rank = int(rec["component_rank_by_core_volume"])
                try:
                    if rank < 1 or rank > len(comps):
                        raise ValueError(
                            f"component rank {rank} exceeds {len(comps)} reconstructed components"
                        )
                    comp_id = comps[rank - 1][0]
                    mask = cc == comp_id

                    feat = lesion_features(
                        mask, strict, extended, pontine,
                        dist_to_pontine, params, reference_img
                    )

                    out = dict(rec)
                    out.update(feat)
                    out["corridor_model_eligible"] = bool(
                        out["primary_objective_cohort"]
                        and float(rec["core_volume_cm3"]) >= CORRIDOR_MODEL_MIN_VOLUME_CM3
                    )
                    rows.append(out)

                    del mask

                except Exception as exc:
                    failures.append({
                        "case_id": case_id,
                        "lesion_id": lesion_id,
                        "error": repr(exc),
                    })

        except Exception as exc:
            for _, rec in casegeo.iterrows():
                failures.append({
                    "case_id": case_id,
                    "lesion_id": str(rec["lesion_id"]),
                    "error": f"case-level failure: {repr(exc)}",
                })
        finally:
            for name in ("cc", "seg", "seg_img"):
                if name in locals():
                    try:
                        del locals()[name]
                    except Exception:
                        pass
            gc.collect()

        if ci == 1 or ci % 25 == 0 or ci == total_cases:
            print(
                f"Phase 1C features: {ci}/{total_cases} cases | "
                f"lesions={len(rows)} | failures={len(failures)}",
                flush=True
            )

    return pd.DataFrame(rows), pd.DataFrame(failures)


def robust_window(arr):
    vals = arr[np.isfinite(arr) & (arr != 0)]
    if vals.size < 100:
        lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    else:
        lo, hi = np.percentile(vals, [1, 99.5])
    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi) or hi <= lo:
        hi = lo + 1
    return lo, hi


def extract_plane(arr, plane, idx):
    if plane == "sagittal":
        return arr[idx, :, :].T, ("P", "A", "I", "S")
    if plane == "coronal":
        return arr[:, idx, :].T, ("L", "R", "I", "S")
    if plane == "axial":
        return arr[:, :, idx].T, ("L", "R", "P", "A")
    raise ValueError(plane)


def axis_for_plane(plane):
    return {"sagittal": 0, "coronal": 1, "axial": 2}[plane]


def annotate(ax, labels):
    left, right, bottom, top = labels
    kw = dict(transform=ax.transAxes, fontsize=7, fontweight="bold")
    ax.text(.01, .5, left, ha="left", va="center", **kw)
    ax.text(.99, .5, right, ha="right", va="center", **kw)
    ax.text(.5, .01, bottom, ha="center", va="bottom", **kw)
    ax.text(.5, .99, top, ha="center", va="top", **kw)


def draw_qc_panel(ax, image, pontine, strict, extended, lesion, plane, idx, title, window):
    im, labels = extract_plane(image, plane, idx)
    ax.imshow(im, cmap="gray", origin="lower", vmin=window[0], vmax=window[1])

    for mask, lw in ((extended, 0.6), (strict, 0.9), (pontine, 1.2), (lesion, 1.4)):
        sl, _ = extract_plane(mask.astype(np.uint8), plane, idx)
        if np.any(sl):
            ax.contour(sl, levels=[0.5], linewidths=lw)

    annotate(ax, labels)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def reconstruct_lesion_mask(row, inventory):
    invmap = inventory.drop_duplicates("case_id").set_index("case_id")
    case_id = str(row["case_id"])
    invrow = invmap.loc[case_id]
    seg_img = nib.as_closest_canonical(nib.load(str(invrow["path_seg"])))
    seg = np.asanyarray(seg_img.dataobj)
    cc, comps = sorted_core_components(seg)
    rank = int(row["component_rank_by_core_volume"])
    if rank < 1 or rank > len(comps):
        raise ValueError("Invalid rank")
    mask = cc == comps[rank-1][0]
    del seg, cc
    return mask


def select_qc_rows(features):
    primary = features[features["primary_objective_cohort"].astype(bool)].copy()
    ext_only = features[
        features["extended_sensitivity_cohort"].astype(bool)
        & ~features["primary_objective_cohort"].astype(bool)
    ].copy()
    negative = features[
        ~features["extended_sensitivity_cohort"].astype(bool)
    ].copy()

    primary = primary.sort_values(
        ["strict_roi_overlap_fraction", "core_volume_cm3"],
        ascending=[False, False]
    ).head(QC_PRIMARY_N)
    primary["qc_stratum"] = "PRIMARY_TOP"

    ext_only = ext_only.sort_values(
        ["extended_roi_overlap_fraction", "min_distance_to_pontine_anchor_mm"],
        ascending=[False, True]
    ).head(QC_EXTENDED_ONLY_N)
    ext_only["qc_stratum"] = "EXTENDED_ONLY"

    negative = negative.sort_values(
        ["min_distance_to_pontine_anchor_mm", "extended_roi_overlap_fraction"],
        ascending=[True, False]
    ).head(QC_NEAR_NEGATIVE_N)
    negative["qc_stratum"] = "NEAR_NEGATIVE"

    return pd.concat([primary, ext_only, negative], ignore_index=True)


def make_qc_pdf(root, features, inventory, reference_img, anatomy, pontine, strict, extended, out_pdf):
    qc = select_qc_rows(features)

    with PdfPages(out_pdf) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(
            .08, .90,
            "PCM Phase 1C — Objective Cohort QC",
            fontsize=18, fontweight="bold"
        )
        txt = (
            "This PDF is quality control, not manual cohort adjudication.\n\n"
            "Contours shown on the common SRI24/BraTS grid:\n"
            "• atlas-derived pontine surrogate from SRI24 LPBA40 brainstem label 182\n"
            "• strict objective ventral-peripontine ROI\n"
            "• extended sensitivity ROI\n"
            "• reconstructed BraTS tumor-core component\n\n"
            "Sample strata:\n"
            f"• {QC_PRIMARY_N} highest strict-overlap PRIMARY lesions\n"
            f"• {QC_EXTENDED_ONLY_N} EXTENDED-only lesions\n"
            f"• {QC_NEAR_NEGATIVE_N} nearest geometric negatives\n\n"
            "No reader labels from Phase 1B are used anywhere in selection."
        )
        fig.text(.08, .80, txt, fontsize=11, va="top", linespacing=1.5)
        pdf.savefig(fig)
        plt.close(fig)

        window = robust_window(anatomy)

        for i, row in qc.iterrows():
            lesion = reconstruct_lesion_mask(row, inventory)
            coords = np.argwhere(lesion)
            c = np.round(coords.mean(axis=0)).astype(int)

            fig, axes = plt.subplots(1, 3, figsize=(11, 4.1))
            for j, plane in enumerate(["sagittal", "coronal", "axial"]):
                axis = axis_for_plane(plane)
                idx = int(c[axis])
                draw_qc_panel(
                    axes[j], anatomy, pontine, strict, extended, lesion,
                    plane, idx, plane, window
                )

            fig.suptitle(
                f"{i+1:02d} | {row['qc_stratum']} | "
                f"{row['case_id']} | {row['lesion_id']}\n"
                f"strict overlap={row['strict_roi_overlap_fraction']:.3f} | "
                f"extended overlap={row['extended_roi_overlap_fraction']:.3f} | "
                f"min pontine-anchor distance={row['min_distance_to_pontine_anchor_mm']:.1f} mm | "
                f"volume={float(row['core_volume_cm3']):.2f} cm³",
                fontsize=10
            )
            fig.tight_layout(rect=[.02, .03, .98, .90])
            pdf.savefig(fig, dpi=160)
            plt.close(fig)

            del lesion, coords
            gc.collect()

            print(f"QC PDF: {i+1}/{len(qc)}", flush=True)



def load_existing_phase1c_features_if_valid(outdir, geometry):
    """
    Reuse Phase 1C feature tables from a prior interrupted run.

    v1.4 wrote the expensive all-lesion feature table and cohort CSVs BEFORE
    entering QC-PDF generation. If that run crashed only in QC, v1.5 should
    not recompute 1,000 cases.

    Returns (features, failures) when a complete compatible cache is found,
    otherwise (None, None).
    """
    features_csv = outdir / "phase1c_all_lesion_objective_features.csv"
    failures_csv = outdir / "phase1c_FAILURES.csv"

    if not features_csv.exists():
        return None, None

    try:
        features = pd.read_csv(features_csv)
    except Exception as exc:
        print(f"Existing Phase 1C feature cache could not be read: {exc!r}")
        return None, None

    required = {
        "case_id",
        "lesion_id",
        "component_rank_by_core_volume",
        "core_volume_cm3",
        "primary_objective_cohort",
        "extended_sensitivity_cohort",
        "corridor_model_eligible",
        "min_distance_to_pontine_anchor_mm",
        "strict_roi_overlap_fraction",
        "extended_roi_overlap_fraction",
    }

    missing = sorted(required - set(features.columns))
    if missing:
        print(
            "Existing Phase 1C feature cache is incompatible; "
            f"missing columns: {missing}"
        )
        return None, None

    # Exact row-count match means the expensive lesion pass completed.
    if len(features) != len(geometry):
        print(
            "Existing Phase 1C feature cache is incomplete: "
            f"{len(features)} rows vs expected {len(geometry)}. Recomputing."
        )
        return None, None

    if failures_csv.exists():
        try:
            failures = pd.read_csv(failures_csv)
        except Exception:
            failures = pd.DataFrame()
    else:
        failures = pd.DataFrame()

    print(
        f"REUSING completed Phase 1C feature cache: "
        f"{len(features)} lesion rows. No 1,000-case recomputation needed."
    )
    return features, failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    args = ap.parse_args()

    root = Path(args.project_root).expanduser().resolve()
    inventory, geometry, inv_csv, geo_csv, reg_summary = load_inputs(root)

    label_path = ensure_sri24_labels(root)

    # Use the first BraTS case as the exact common reference grid.
    ref_path = Path(str(inventory.iloc[0]["path_t1c"]))
    reference_img = nib.as_closest_canonical(nib.load(str(ref_path)))

    if tuple(reference_img.shape) != (240, 240, 155):
        raise RuntimeError(
            f"Unexpected BraTS reference shape: {reference_img.shape}; "
            "Phase 1B.4 established 240x240x155."
        )

    (
        labels,
        brainstem,
        pontine,
        strict,
        extended,
        dist_to_pontine,
        params,
    ) = prepare_brainstem_and_rois(
        label_path, reference_img
    )

    outdir = root / "derived" / "objective_cohort" / "phase1c"
    outdir.mkdir(parents=True, exist_ok=True)

    # Save atlas-derived masks for full reproducibility.
    brainstem_path = outdir / "SRI24_LPBA40_BRAINSTEM_label182.nii.gz"
    pontine_path = outdir / "SRI24_PONTINE_SURROGATE_from_LPBA40_brainstem.nii.gz"
    strict_path = outdir / "PCM_STRICT_UPPER_VENTRAL_BRAINSTEM_ROI.nii.gz"
    extended_path = outdir / "PCM_EXTENDED_UPPER_VENTRAL_BRAINSTEM_ROI.nii.gz"

    save_mask(brainstem, reference_img, brainstem_path)
    save_mask(pontine, reference_img, pontine_path)
    save_mask(strict, reference_img, strict_path)
    save_mask(extended, reference_img, extended_path)

    params["sri24_label_map"] = str(label_path)
    params["reference_brats_t1c"] = str(ref_path)
    params["brainstem_mask_nifti"] = str(brainstem_path)
    params["pontine_surrogate_nifti"] = str(pontine_path)
    params["strict_roi_nifti"] = str(strict_path)
    params["extended_roi_nifti"] = str(extended_path)

    params_path = outdir / "phase1c_objective_definition.json"
    params_path.write_text(
        json.dumps(params, indent=2),
        encoding="utf-8"
    )

    features, failures = load_existing_phase1c_features_if_valid(
        outdir, geometry
    )

    if features is None:
        features, failures = run_features(
            inventory, geometry, reference_img,
            pontine, strict, extended, dist_to_pontine, params
        )
    else:
        print("Skipping lesion-feature reconstruction and proceeding directly to QC/summary.")

    if len(features) != len(geometry):
        print(
            f"WARNING: feature rows={len(features)} while geometry rows={len(geometry)}",
            flush=True
        )

    features_csv = outdir / "phase1c_all_lesion_objective_features.csv"
    primary_csv = outdir / "phase1c_PRIMARY_objective_cohort.csv"
    extended_csv = outdir / "phase1c_EXTENDED_sensitivity_cohort.csv"
    corridor_csv = outdir / "phase1c_CORRIDOR_MODEL_ELIGIBLE.csv"
    failures_csv = outdir / "phase1c_FAILURES.csv"

    features.to_csv(features_csv, index=False)
    failures.to_csv(failures_csv, index=False)

    primary = features[
        features["primary_objective_cohort"].astype(bool)
    ].copy()
    extended_df = features[
        features["extended_sensitivity_cohort"].astype(bool)
    ].copy()
    corridor = features[
        features["corridor_model_eligible"].astype(bool)
    ].copy()

    primary.to_csv(primary_csv, index=False)
    extended_df.to_csv(extended_csv, index=False)
    corridor.to_csv(corridor_csv, index=False)

    # QC anatomy is the stripped SRI24 image from Phase 1B.4.
    anatomy_path = find_sri24_anatomy(root)
    qc_pdf = outdir / "PCM_PHASE1C_OBJECTIVE_COHORT_QC.pdf"

    if anatomy_path is not None:
        anat_img = nib.as_closest_canonical(nib.load(str(anatomy_path)))
        if anat_img.ndim == 4:
            arr = np.asanyarray(anat_img.dataobj[..., 0]).astype(np.float32)
            hdr = anat_img.header.copy()
            hdr.set_data_shape(arr.shape)
            anat_img = nib.Nifti1Image(arr, anat_img.affine, header=hdr)
        anat_res = resample_from_to(
            anat_img,
            (tuple(reference_img.shape), reference_img.affine),
            order=1
        )
        anatomy = np.asanyarray(anat_res.dataobj).astype(np.float32, copy=False)
        make_qc_pdf(
            root, features, inventory, reference_img,
            anatomy, pontine, strict, extended, qc_pdf
        )
        del anatomy, anat_img, anat_res
    else:
        print("SRI24 stripped anatomy not found; skipping QC PDF.")

    def unique_cases(df):
        return int(df["case_id"].nunique()) if len(df) else 0

    summary = f"""PCM PHASE 1C — OBJECTIVE GEOMETRIC COHORT
=========================================
Construct:
Upper ventral brainstem / petroclival-region meningioma phenotype.
This is a spatial phenotype, NOT a claim of petroclival dural origin.

Manual Phase 1B labels used in cohort construction: NO

Input lesion components: {len(geometry)}
Lesion components successfully measured: {len(features)}
Failures: {len(failures)}

PRIMARY objective cohort lesions: {len(primary)}
PRIMARY objective cohort cases: {unique_cases(primary)}

EXTENDED sensitivity cohort lesions: {len(extended_df)}
EXTENDED sensitivity cohort cases: {unique_cases(extended_df)}

CORRIDOR-MODEL-ELIGIBLE primary lesions (>= {CORRIDOR_MODEL_MIN_VOLUME_CM3:.2f} cm3): {len(corridor)}
CORRIDOR-MODEL-ELIGIBLE cases: {unique_cases(corridor)}

SRI24 anchor: LPBA40 brainstem label 182
Pontine surrogate method: {params['pontine_surrogate_method']}
Pontine surrogate dimensions LR/AP/SI (mm): {params['pontine_surrogate_dimensions_mm_LR_AP_SI']}
Strict ROI radius from pons (mm): {params['strict_radius_mm']:.2f}
Extended ROI radius from pons (mm): {params['extended_radius_mm']:.2f}
Primary minimum strict ROI overlap fraction: {PRIMARY_MIN_OVERLAP:.2f}
Extended minimum ROI overlap fraction: {EXTENDED_MIN_OVERLAP:.2f}

Primary rule:
- lesion centroid inside STRICT ROI
- AND >= {PRIMARY_MIN_OVERLAP:.0%} of tumor core inside STRICT ROI

Extended sensitivity rule:
- primary rule OR centroid inside EXTENDED ROI
- OR >= {EXTENDED_MIN_OVERLAP:.0%} of tumor core inside EXTENDED ROI

Outputs:
- {features_csv}
- {primary_csv}
- {extended_csv}
- {corridor_csv}
- {params_path}
- {brainstem_path}
- {pontine_path}
- {strict_path}
- {extended_path}
- {qc_pdf if anatomy_path is not None else 'QC PDF skipped'}
"""
    summary_path = outdir / "phase1c_summary.txt"
    summary_path.write_text(summary, encoding="utf-8")
    print()
    print(summary)


if __name__ == "__main__":
    main()
