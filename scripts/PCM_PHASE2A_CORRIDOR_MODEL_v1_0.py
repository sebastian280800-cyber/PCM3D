#!/usr/bin/env python3
"""
PCM_PHASE2A_CORRIDOR_MODEL_v1_0.py

Phase 2A:
Compute raw geometric corridor metrics for four prespecified skull-base
approach-family surrogates over the Phase 1C corridor-model-eligible cohort.

No "best approach" score is generated.
No clinical outcome, cranial-nerve, vessel, labyrinth, or bone-drilling risk
is inferred in this phase.

Expected Phase 1C cohort:
- 156 lesions
- 155 cases

Approach families:
- EEA_TRANSCLIVAL
- ANTERIOR_PETROSAL_KAWASE (L/R)
- POSTERIOR_PETROSAL_RETROLABYRINTHINE (L/R)
- RETROSIGMOID (L/R)

Canonical and perturbation rays follow the locked Phase 2A specification.
"""

from pathlib import Path
import argparse
import gc
import json
import math

import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.processing import resample_from_to
from scipy import ndimage
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


SOURCE_RADIUS_MM = 150.0
RAY_STEP_MM = 0.5
MAX_SURFACE_POINTS_FOR_ANGLES = 12000

APPROACHES = {
    "EEA_TRANSCLIVAL": {
        "canonical_azimuth_deg": 0.0,
        "canonical_elevation_deg": 0.0,
        "azimuth_offsets_deg": [-10.0, 0.0, 10.0],
        "elevation_offsets_deg": [-10.0, 0.0, 10.0],
        "sides": ["MIDLINE"],
    },
    "ANTERIOR_PETROSAL_KAWASE": {
        "canonical_azimuth_deg": 45.0,
        "canonical_elevation_deg": 20.0,
        "azimuth_offsets_deg": [-15.0, 0.0, 15.0],
        "elevation_offsets_deg": [-10.0, 0.0, 10.0],
        "sides": ["LEFT", "RIGHT"],
    },
    "POSTERIOR_PETROSAL_RETROLABYRINTHINE": {
        "canonical_azimuth_deg": 90.0,
        "canonical_elevation_deg": 5.0,
        "azimuth_offsets_deg": [-15.0, 0.0, 15.0],
        "elevation_offsets_deg": [-10.0, 0.0, 10.0],
        "sides": ["LEFT", "RIGHT"],
    },
    "RETROSIGMOID": {
        "canonical_azimuth_deg": 135.0,
        "canonical_elevation_deg": 0.0,
        "azimuth_offsets_deg": [-15.0, 0.0, 15.0],
        "elevation_offsets_deg": [-10.0, 0.0, 10.0],
        "sides": ["LEFT", "RIGHT"],
    },
}

METRICS = [
    "intracranial_depth_mm",
    "centroid_depth_mm",
    "angular_aperture_median_deg",
    "angular_aperture_p90_deg",
    "angular_aperture_max_deg",
    "normal_brain_intersection_length_mm",
    "cerebellum_intersection_length_mm",
    "brainstem_intersection_length_mm",
    "minimum_brainstem_clearance_mm",
    "minimum_pontine_anchor_clearance_mm",
    "tumor_facing_surface_fraction",
    "brainstem_side_relation_deg",
]


def boolify(series):
    if series.dtype == bool:
        return series
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y"])
    )


def load_nifti_3d(path, discrete=False):
    img = nib.load(str(path))

    if img.ndim == 4 and img.shape[3] == 1:
        arr = np.asanyarray(img.dataobj[..., 0])
        hdr = img.header.copy()
        hdr.set_data_shape(arr.shape)
        img = nib.Nifti1Image(arr, img.affine, header=hdr)
    elif img.ndim != 3:
        raise ValueError(
            f"Expected 3D NIfTI or trailing-singleton 4D NIfTI: "
            f"{path} shape={img.shape}"
        )

    img = nib.as_closest_canonical(img)

    if discrete:
        arr = np.rint(np.asanyarray(img.dataobj)).astype(np.int32)
    else:
        arr = np.asanyarray(img.dataobj).astype(np.float32, copy=False)

    return img, arr


def find_first_existing(paths):
    for p in paths:
        if p is not None and Path(p).exists():
            return Path(p)
    return None


def find_sri24_anatomy(root):
    base = root / "atlases" / "sri24_stripped"
    candidates = (
        list(base.rglob("late.nii"))
        + list(base.rglob("late.nii.gz"))
        + list(base.rglob("*.nii"))
        + list(base.rglob("*.nii.gz"))
    )
    if not candidates:
        return None

    seen = set()
    ordered = []
    for p in candidates:
        if p not in seen:
            seen.add(p)
            ordered.append(p)

    def score(p):
        n = p.name.lower()
        s = 0
        if n in ("late.nii", "late.nii.gz"):
            s += 100
        if "late" in n:
            s += 30
        if "label" in n or "mask" in n:
            s -= 100
        return s

    return max(ordered, key=score)


def load_inputs(root):
    phase1c = root / "derived" / "objective_cohort" / "phase1c"
    cohort_csv = phase1c / "phase1c_CORRIDOR_MODEL_ELIGIBLE.csv"
    definition_json = phase1c / "phase1c_objective_definition.json"
    brainstem_path = phase1c / "SRI24_LPBA40_BRAINSTEM_label182.nii.gz"
    pontine_path = phase1c / "SRI24_PONTINE_SURROGATE_from_LPBA40_brainstem.nii.gz"

    required = [cohort_csv, definition_json, brainstem_path, pontine_path]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required Phase 1C artifacts:\n" + "\n".join(missing)
        )

    cohort = pd.read_csv(cohort_csv)
    definition = json.loads(definition_json.read_text(encoding="utf-8"))

    required_cols = {
        "case_id",
        "lesion_id",
        "component_rank_by_core_volume",
        "core_volume_cm3",
        "seg_path",
        "primary_objective_cohort",
        "corridor_model_eligible",
    }
    missing_cols = sorted(required_cols - set(cohort.columns))
    if missing_cols:
        raise ValueError(
            f"Phase 1C corridor cohort missing columns: {missing_cols}"
        )

    primary = boolify(cohort["primary_objective_cohort"])
    eligible = boolify(cohort["corridor_model_eligible"])
    bad = cohort[~primary | ~eligible]
    if len(bad):
        raise RuntimeError(
            f"Corridor cohort contains {len(bad)} row(s) not marked "
            "primary + corridor_model_eligible."
        )

    ref_path = Path(str(definition.get("reference_brats_t1c", "")))
    if not ref_path.exists():
        raise FileNotFoundError(
            "Reference BraTS T1c from Phase 1C JSON not found: "
            f"{ref_path}"
        )

    label_path = Path(str(definition.get("sri24_label_map", "")))
    if not label_path.exists():
        # Known Phase 1C fallback.
        label_path = root / "atlases" / "sri24_labels" / "lpba40_DISCRETE_SANITIZED.nii.gz"
    if not label_path.exists():
        raise FileNotFoundError(
            "Validated LPBA40 discrete label map not found."
        )

    anatomy_path = find_sri24_anatomy(root)
    if anatomy_path is None:
        raise FileNotFoundError(
            "Could not locate stripped SRI24 anatomy under "
            f"{root / 'atlases' / 'sri24_stripped'}"
        )

    return {
        "phase1c_dir": phase1c,
        "cohort": cohort,
        "definition": definition,
        "reference_t1c": ref_path,
        "brainstem_path": brainstem_path,
        "pontine_path": pontine_path,
        "label_path": label_path,
        "anatomy_path": anatomy_path,
    }


def grids_match(a, b, atol=1e-4):
    return (
        tuple(a.shape[:3]) == tuple(b.shape[:3])
        and np.allclose(a.affine, b.affine, atol=atol)
    )


def to_reference(img, arr, reference_img, order):
    if grids_match(img, reference_img):
        return arr

    tmp = nib.Nifti1Image(arr, img.affine, header=img.header.copy())
    res = resample_from_to(
        tmp,
        (tuple(reference_img.shape[:3]), reference_img.affine),
        order=order,
    )
    out = np.asanyarray(res.dataobj)
    if order == 0:
        out = np.rint(out).astype(arr.dtype)
    return out


def largest_component(mask):
    cc, n = ndimage.label(
        mask,
        structure=ndimage.generate_binary_structure(3, 2)
    )
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, cc, range(1, n + 1))
    keep = int(np.argmax(sizes)) + 1
    return cc == keep


def make_brain_support(anatomy):
    finite = np.isfinite(anatomy)
    vals = np.abs(anatomy[finite])
    pos = vals[vals > 0]
    if pos.size == 0:
        raise RuntimeError("SRI24 anatomy contains no positive voxels.")

    eps = max(float(np.percentile(pos, 0.5)) * 0.05, 1e-8)
    mask = finite & (np.abs(anatomy) > eps)
    mask = ndimage.binary_closing(mask, iterations=1)
    mask = ndimage.binary_fill_holes(mask)
    mask = largest_component(mask)
    return mask


def sorted_core_components(seg, min_component_voxels=50):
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


def reconstruct_lesion(row, reference_img):
    seg_img, seg = load_nifti_3d(Path(str(row["seg_path"])), discrete=True)
    seg = to_reference(seg_img, seg, reference_img, order=0)

    cc, comps = sorted_core_components(seg)
    rank = int(row["component_rank_by_core_volume"])
    if rank < 1 or rank > len(comps):
        raise ValueError(
            f"component rank {rank} exceeds {len(comps)} reconstructed components"
        )

    comp_id = comps[rank - 1][0]
    mask = cc == comp_id
    coords = np.argwhere(mask)

    if coords.size == 0:
        raise ValueError("Reconstructed tumor component is empty.")

    centroid_vox = coords.mean(axis=0)
    centroid_world = nib.affines.apply_affine(
        reference_img.affine,
        centroid_vox
    )

    eroded = ndimage.binary_erosion(
        mask,
        structure=ndimage.generate_binary_structure(3, 1),
        border_value=0,
    )
    surface = mask & ~eroded
    surface_vox = np.argwhere(surface)

    if len(surface_vox) > MAX_SURFACE_POINTS_FOR_ANGLES:
        idx = np.linspace(
            0,
            len(surface_vox) - 1,
            MAX_SURFACE_POINTS_FOR_ANGLES,
            dtype=int,
        )
        surface_vox_angles = surface_vox[idx]
    else:
        surface_vox_angles = surface_vox

    surface_world = nib.affines.apply_affine(
        reference_img.affine,
        surface_vox_angles
    )

    return mask, centroid_vox, centroid_world, surface_world


def direction_vector(azimuth_deg, elevation_deg, side):
    a = math.radians(float(azimuth_deg))
    e = math.radians(float(elevation_deg))

    if side == "MIDLINE":
        dx = math.sin(a) * math.cos(e)
    else:
        sign = -1.0 if side == "LEFT" else 1.0
        dx = sign * math.sin(a) * math.cos(e)

    dy = math.cos(a) * math.cos(e)
    dz = math.sin(e)

    v = np.array([dx, dy, dz], dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("Zero approach direction vector.")
    return v / n


def approach_variants():
    rows = []
    for name, spec in APPROACHES.items():
        ca = spec["canonical_azimuth_deg"]
        ce = spec["canonical_elevation_deg"]

        for side in spec["sides"]:
            for da in spec["azimuth_offsets_deg"]:
                for de in spec["elevation_offsets_deg"]:
                    az = ca + da
                    el = ce + de
                    canonical = (abs(da) < 1e-9 and abs(de) < 1e-9)
                    rows.append({
                        "approach_family": name,
                        "side": side,
                        "azimuth_deg": az,
                        "elevation_deg": el,
                        "azimuth_offset_deg": da,
                        "elevation_offset_deg": de,
                        "canonical_ray": canonical,
                    })
    return pd.DataFrame(rows)


def sample_segment_world(p0, p1, step_mm=RAY_STEP_MM, include_endpoint=True):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    if dist == 0:
        return p0[None, :], 0.0

    n = max(2, int(math.ceil(dist / step_mm)) + 1)
    t = np.linspace(
        0.0,
        1.0,
        n,
        endpoint=include_endpoint,
        dtype=float,
    )
    pts = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
    actual_step = dist / max(n - 1, 1)
    return pts, actual_step


def world_to_voxel(points_world, inv_affine):
    return nib.affines.apply_affine(inv_affine, np.asarray(points_world))


def nearest_mask_values(mask, points_world, inv_affine):
    vox = world_to_voxel(points_world, inv_affine)
    idx = np.rint(vox).astype(int)

    inside = (
        (idx[:, 0] >= 0) & (idx[:, 0] < mask.shape[0])
        & (idx[:, 1] >= 0) & (idx[:, 1] < mask.shape[1])
        & (idx[:, 2] >= 0) & (idx[:, 2] < mask.shape[2])
    )

    vals = np.zeros(len(idx), dtype=bool)
    good = idx[inside]
    vals[inside] = mask[good[:, 0], good[:, 1], good[:, 2]]
    return vals, vox, inside


def continuous_distance_values(distance_map, points_world, inv_affine):
    vox = world_to_voxel(points_world, inv_affine)
    coords = [vox[:, 0], vox[:, 1], vox[:, 2]]
    vals = ndimage.map_coordinates(
        distance_map.astype(np.float32, copy=False),
        coords,
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )
    return vals


def angle_deg(v1, v2):
    a = np.asarray(v1, dtype=float)
    b = np.asarray(v2, dtype=float)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return np.nan
    c = float(np.dot(a, b) / (na * nb))
    c = float(np.clip(c, -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def surface_angular_metrics(entry_world, target_world, surface_world):
    ref = np.asarray(target_world) - np.asarray(entry_world)
    ref_norm = np.linalg.norm(ref)
    if ref_norm == 0 or len(surface_world) == 0:
        return np.nan, np.nan, np.nan

    vec = surface_world - np.asarray(entry_world)[None, :]
    norms = np.linalg.norm(vec, axis=1)
    good = norms > 1e-8
    if not np.any(good):
        return np.nan, np.nan, np.nan

    vec = vec[good]
    norms = norms[good]
    dots = (vec @ ref) / (norms * ref_norm)
    angles = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))

    return (
        float(np.median(angles)),
        float(np.percentile(angles, 90)),
        float(np.max(angles)),
    )


def tumor_facing_fraction(entry_world, target_world, surface_world):
    toward_entry = np.asarray(entry_world) - np.asarray(target_world)
    n = np.linalg.norm(toward_entry)
    if n == 0 or len(surface_world) == 0:
        return np.nan
    toward_entry = toward_entry / n

    radial = surface_world - np.asarray(target_world)[None, :]
    norms = np.linalg.norm(radial, axis=1)
    good = norms > 1e-8
    if not np.any(good):
        return np.nan

    dots = radial[good] @ toward_entry
    return float(np.mean(dots > 0))


def evaluate_ray(
    lesion_mask,
    target_world,
    surface_world,
    pontine_center_world,
    source_world,
    brain_support,
    cerebellum,
    brainstem,
    brainstem_distance,
    pontine_distance,
    inv_affine,
):
    out = {
        "ray_status": "OK",
        "ray_error": "",
    }

    # Source -> target: locate first atlas brain-support entry.
    source_to_target, _ = sample_segment_world(
        source_world,
        target_world,
        step_mm=RAY_STEP_MM,
    )
    brain_vals, _, _ = nearest_mask_values(
        brain_support,
        source_to_target,
        inv_affine,
    )

    hit = np.flatnonzero(brain_vals)
    if len(hit) == 0:
        out["ray_status"] = "NO_BRAIN_ENTRY"
        out["ray_error"] = (
            "No SRI24 brain-support intersection between source and target."
        )
        return out

    entry_idx = int(hit[0])
    entry_world = source_to_target[entry_idx].astype(float)

    # Trace from entry through target and 20 mm beyond target in the same
    # direction. The extension handles non-convex lesions whose geometric
    # centroid can lie outside the binary component.
    center_vec = np.asarray(target_world) - entry_world
    center_len = float(np.linalg.norm(center_vec))
    if center_len <= 0:
        out["ray_status"] = "ZERO_CENTERLINE"
        out["ray_error"] = "Entry equals target."
        return out

    center_unit = center_vec / center_len
    extended_end = np.asarray(target_world) + 20.0 * center_unit

    centerline, step = sample_segment_world(
        entry_world,
        extended_end,
        step_mm=RAY_STEP_MM,
    )

    tumor_vals, _, _ = nearest_mask_values(
        lesion_mask,
        centerline,
        inv_affine,
    )
    tumor_hit = np.flatnonzero(tumor_vals)

    if len(tumor_hit) == 0:
        out["ray_status"] = "NO_TUMOR_INTERSECTION"
        out["ray_error"] = (
            "Entry-to-centroid centerline did not intersect reconstructed tumor."
        )
        return out

    first_tumor_idx = int(tumor_hit[0])
    tumor_contact_world = centerline[first_tumor_idx].astype(float)

    intracranial_depth = float(
        np.linalg.norm(tumor_contact_world - entry_world)
    )
    centroid_depth = float(
        np.linalg.norm(np.asarray(target_world) - entry_world)
    )

    # Pre-tumor samples. Exclude first tumor-positive point itself.
    pre = centerline[:first_tumor_idx]
    if len(pre) == 0:
        pre = centerline[:1]

    brain_pre, _, _ = nearest_mask_values(
        brain_support,
        pre,
        inv_affine,
    )
    cereb_pre, _, _ = nearest_mask_values(
        cerebellum,
        pre,
        inv_affine,
    )
    stem_pre, _, _ = nearest_mask_values(
        brainstem,
        pre,
        inv_affine,
    )

    brain_len = float(np.sum(brain_pre) * step)
    cereb_len = float(np.sum(cereb_pre) * step)
    stem_len = float(np.sum(stem_pre) * step)

    stem_dist = continuous_distance_values(
        brainstem_distance,
        pre,
        inv_affine,
    )
    pont_dist = continuous_distance_values(
        pontine_distance,
        pre,
        inv_affine,
    )

    valid_stem = stem_dist[np.isfinite(stem_dist)]
    valid_pont = pont_dist[np.isfinite(pont_dist)]

    min_stem = (
        float(np.min(valid_stem))
        if valid_stem.size
        else np.nan
    )
    min_pont = (
        float(np.min(valid_pont))
        if valid_pont.size
        else np.nan
    )

    ang_med, ang_p90, ang_max = surface_angular_metrics(
        entry_world,
        target_world,
        surface_world,
    )
    facing = tumor_facing_fraction(
        entry_world,
        target_world,
        surface_world,
    )

    relation = angle_deg(
        entry_world - np.asarray(target_world),
        np.asarray(pontine_center_world) - np.asarray(target_world),
    )

    out.update({
        "entry_world_R_mm": float(entry_world[0]),
        "entry_world_A_mm": float(entry_world[1]),
        "entry_world_S_mm": float(entry_world[2]),
        "tumor_contact_world_R_mm": float(tumor_contact_world[0]),
        "tumor_contact_world_A_mm": float(tumor_contact_world[1]),
        "tumor_contact_world_S_mm": float(tumor_contact_world[2]),
        "intracranial_depth_mm": intracranial_depth,
        "centroid_depth_mm": centroid_depth,
        "angular_aperture_median_deg": ang_med,
        "angular_aperture_p90_deg": ang_p90,
        "angular_aperture_max_deg": ang_max,
        "normal_brain_intersection_length_mm": brain_len,
        "cerebellum_intersection_length_mm": cereb_len,
        "brainstem_intersection_length_mm": stem_len,
        "minimum_brainstem_clearance_mm": min_stem,
        "minimum_pontine_anchor_clearance_mm": min_pont,
        "tumor_facing_surface_fraction": facing,
        "brainstem_side_relation_deg": relation,
    })
    return out


def summarize_variants(ray_df):
    rows = []

    group_cols = [
        "case_id",
        "lesion_id",
        "core_volume_cm3",
        "approach_family",
        "side",
    ]

    for keys, g in ray_df.groupby(group_cols, sort=False):
        row = dict(zip(group_cols, keys))
        ok = g[g["ray_status"] == "OK"].copy()

        row["n_rays_expected"] = int(len(g))
        row["n_rays_successful"] = int(len(ok))
        row["ray_success_fraction"] = (
            float(len(ok) / len(g)) if len(g) else np.nan
        )

        canonical = ok[ok["canonical_ray"].astype(bool)]

        for metric in METRICS:
            if len(canonical) == 1:
                row[f"{metric}__canonical"] = float(
                    canonical.iloc[0][metric]
                )
            else:
                row[f"{metric}__canonical"] = np.nan

            vals = pd.to_numeric(
                ok[metric],
                errors="coerce",
            ).dropna().to_numpy(dtype=float)

            if len(vals):
                row[f"{metric}__sensitivity_median"] = float(np.median(vals))
                row[f"{metric}__sensitivity_min"] = float(np.min(vals))
                row[f"{metric}__sensitivity_max"] = float(np.max(vals))
                mean = float(np.mean(vals))
                if len(vals) > 1 and abs(mean) > 1e-12:
                    row[f"{metric}__sensitivity_cv"] = float(
                        np.std(vals, ddof=1) / abs(mean)
                    )
                else:
                    row[f"{metric}__sensitivity_cv"] = np.nan
            else:
                row[f"{metric}__sensitivity_median"] = np.nan
                row[f"{metric}__sensitivity_min"] = np.nan
                row[f"{metric}__sensitivity_max"] = np.nan
                row[f"{metric}__sensitivity_cv"] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)


def robust_window(arr):
    vals = arr[np.isfinite(arr) & (arr != 0)]
    if vals.size < 100:
        lo = float(np.nanmin(arr))
        hi = float(np.nanmax(arr))
    else:
        lo, hi = np.percentile(vals, [1, 99.5])
    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi) or hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def extract_plane(arr, plane, idx):
    if plane == "sagittal":
        return arr[idx, :, :].T, ("P", "A", "I", "S")
    if plane == "coronal":
        return arr[:, idx, :].T, ("L", "R", "I", "S")
    if plane == "axial":
        return arr[:, :, idx].T, ("L", "R", "P", "A")
    raise ValueError(plane)


def annotate_orientation(ax, labels):
    left, right, bottom, top = labels
    kw = dict(
        transform=ax.transAxes,
        fontsize=7,
        fontweight="bold",
    )
    ax.text(.01, .5, left, ha="left", va="center", **kw)
    ax.text(.99, .5, right, ha="right", va="center", **kw)
    ax.text(.5, .01, bottom, ha="center", va="bottom", **kw)
    ax.text(.5, .99, top, ha="center", va="top", **kw)


def project_world_polyline_to_plane(points_world, affine, plane):
    inv = np.linalg.inv(affine)
    vox = nib.affines.apply_affine(inv, points_world)

    if plane == "sagittal":
        return vox[:, 1], vox[:, 2]
    if plane == "coronal":
        return vox[:, 0], vox[:, 2]
    if plane == "axial":
        return vox[:, 0], vox[:, 1]
    raise ValueError(plane)


def plot_mask_contour(ax, mask, plane, idx, linewidth=0.8):
    sl, _ = extract_plane(mask.astype(np.uint8), plane, idx)
    if np.any(sl):
        ax.contour(sl, levels=[0.5], linewidths=linewidth)


def choose_qc_cases(cohort, canonical_ray_df, n=12):
    good = canonical_ray_df[
        (canonical_ray_df["canonical_ray"].astype(bool))
        & (canonical_ray_df["ray_status"] == "OK")
    ]
    counts = good.groupby("lesion_id").size()
    complete = counts[counts == 7].index

    pool = cohort[cohort["lesion_id"].isin(complete)].copy()
    if len(pool) <= n:
        return pool

    pool = pool.sort_values("core_volume_cm3").reset_index(drop=True)
    positions = np.linspace(0, len(pool) - 1, n, dtype=int)
    return pool.iloc[positions].copy()


def make_qc_pdf(
    qc_rows,
    ray_df,
    anatomy,
    reference_img,
    brainstem,
    pontine,
    out_pdf,
):
    window = robust_window(anatomy)

    with PdfPages(out_pdf) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(
            .08, .90,
            "PCM Phase 2A — Geometric Corridor QC",
            fontsize=18,
            fontweight="bold",
        )
        body = (
            "QC only — not approach ranking.\n\n"
            "Each case displays the SRI24 anatomy at the tumor centroid with "
            "projected CANONICAL centerlines for the seven approach-side "
            "surrogates:\n"
            "• EEA transclival\n"
            "• Kawase left/right\n"
            "• posterior petrosal / retrolabyrinthine left/right\n"
            "• retrosigmoid left/right\n\n"
            "The tumor component, LPBA40 brainstem and atlas-derived pontine "
            "surrogate are shown as contours.\n\n"
            "Centerlines are 2D projections of the 3D entry-to-centroid "
            "segments. They are not literal surgical trajectories."
        )
        fig.text(
            .08, .80,
            body,
            fontsize=11,
            va="top",
            linespacing=1.5,
        )
        pdf.savefig(fig)
        plt.close(fig)

        for i, row in qc_rows.reset_index(drop=True).iterrows():
            lesion_id = str(row["lesion_id"])
            seg_img, seg = load_nifti_3d(
                Path(str(row["seg_path"])),
                discrete=True,
            )
            seg = to_reference(
                seg_img,
                seg,
                reference_img,
                order=0,
            )
            cc, comps = sorted_core_components(seg)
            rank = int(row["component_rank_by_core_volume"])
            lesion = cc == comps[rank - 1][0]
            coords = np.argwhere(lesion)
            c = np.round(coords.mean(axis=0)).astype(int)

            canonical = ray_df[
                (ray_df["lesion_id"].astype(str) == lesion_id)
                & ray_df["canonical_ray"].astype(bool)
                & (ray_df["ray_status"] == "OK")
            ].copy()

            fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
            handles = []
            labels = []

            for j, plane in enumerate(
                ["sagittal", "coronal", "axial"]
            ):
                idx = int(c[{"sagittal": 0, "coronal": 1, "axial": 2}[plane]])
                img_sl, orientation = extract_plane(
                    anatomy,
                    plane,
                    idx,
                )
                axes[j].imshow(
                    img_sl,
                    cmap="gray",
                    origin="lower",
                    vmin=window[0],
                    vmax=window[1],
                )
                plot_mask_contour(
                    axes[j],
                    brainstem,
                    plane,
                    idx,
                    linewidth=0.8,
                )
                plot_mask_contour(
                    axes[j],
                    pontine,
                    plane,
                    idx,
                    linewidth=1.0,
                )
                plot_mask_contour(
                    axes[j],
                    lesion,
                    plane,
                    idx,
                    linewidth=1.4,
                )

                for _, rr in canonical.iterrows():
                    entry = np.array([
                        rr["entry_world_R_mm"],
                        rr["entry_world_A_mm"],
                        rr["entry_world_S_mm"],
                    ], dtype=float)
                    target = np.array([
                        rr["target_world_R_mm"],
                        rr["target_world_A_mm"],
                        rr["target_world_S_mm"],
                    ], dtype=float)

                    x, y = project_world_polyline_to_plane(
                        np.vstack([entry, target]),
                        reference_img.affine,
                        plane,
                    )
                    h, = axes[j].plot(
                        x,
                        y,
                        linewidth=1.0,
                        alpha=0.85,
                    )

                    if j == 0:
                        short = (
                            "EEA"
                            if rr["approach_family"] == "EEA_TRANSCLIVAL"
                            else (
                                "KAW"
                                if rr["approach_family"] == "ANTERIOR_PETROSAL_KAWASE"
                                else (
                                    "PPR"
                                    if rr["approach_family"] == "POSTERIOR_PETROSAL_RETROLABYRINTHINE"
                                    else "RS"
                                )
                            )
                        )
                        side = (
                            ""
                            if rr["side"] == "MIDLINE"
                            else "-" + rr["side"][0]
                        )
                        handles.append(h)
                        labels.append(short + side)

                annotate_orientation(
                    axes[j],
                    orientation,
                )
                axes[j].set_title(
                    f"{plane} projection",
                    fontsize=9,
                )
                axes[j].set_xticks([])
                axes[j].set_yticks([])

            if handles:
                fig.legend(
                    handles,
                    labels,
                    loc="lower center",
                    ncol=7,
                    fontsize=8,
                )

            fig.suptitle(
                f"{i+1:02d} | {row['case_id']} | {lesion_id} | "
                f"volume={float(row['core_volume_cm3']):.2f} cm³",
                fontsize=10.5,
            )
            fig.tight_layout(rect=[.02, .10, .98, .90])
            pdf.savefig(fig, dpi=160)
            plt.close(fig)

            del seg, cc, lesion, coords
            gc.collect()

            print(
                f"Phase 2A QC: {i+1}/{len(qc_rows)}",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    args = ap.parse_args()

    root = Path(args.project_root).expanduser().resolve()
    inp = load_inputs(root)
    cohort = inp["cohort"].copy()
    definition = inp["definition"]

    outdir = (
        root
        / "derived"
        / "corridor_model"
        / "phase2a"
    )
    outdir.mkdir(parents=True, exist_ok=True)

    reference_img, _ = load_nifti_3d(
        inp["reference_t1c"],
        discrete=False,
    )

    # Load SRI24 anatomy and atlas masks into the exact Phase 1C reference grid.
    anat_img, anatomy = load_nifti_3d(
        inp["anatomy_path"],
        discrete=False,
    )
    anatomy = to_reference(
        anat_img,
        anatomy,
        reference_img,
        order=1,
    )

    bs_img, brainstem = load_nifti_3d(
        inp["brainstem_path"],
        discrete=True,
    )
    brainstem = (
        to_reference(
            bs_img,
            brainstem,
            reference_img,
            order=0,
        )
        > 0
    )

    p_img, pontine = load_nifti_3d(
        inp["pontine_path"],
        discrete=True,
    )
    pontine = (
        to_reference(
            p_img,
            pontine,
            reference_img,
            order=0,
        )
        > 0
    )

    label_img, labels = load_nifti_3d(
        inp["label_path"],
        discrete=True,
    )
    labels = to_reference(
        label_img,
        labels,
        reference_img,
        order=0,
    )
    cerebellum = labels == 181

    brain_support = make_brain_support(anatomy)

    zooms = np.array(
        reference_img.header.get_zooms()[:3],
        dtype=float,
    )
    brainstem_distance = ndimage.distance_transform_edt(
        ~brainstem,
        sampling=zooms,
    )
    pontine_distance = ndimage.distance_transform_edt(
        ~pontine,
        sampling=zooms,
    )

    pontine_coords = np.argwhere(pontine)
    if pontine_coords.size == 0:
        raise RuntimeError("Pontine surrogate mask is empty.")
    pontine_center_vox = pontine_coords.mean(axis=0)
    pontine_center_world = nib.affines.apply_affine(
        reference_img.affine,
        pontine_center_vox,
    )

    inv_affine = np.linalg.inv(reference_img.affine)
    variants = approach_variants()

    expected_rays_per_lesion = len(variants)
    print(
        f"Phase 2A cohort: {len(cohort)} lesions / "
        f"{cohort['case_id'].nunique()} cases"
    )
    print(
        f"Approach variants per lesion: {expected_rays_per_lesion} "
        f"(7 canonical + {expected_rays_per_lesion - 7} perturbed)"
    )
    print(
        f"Expected total rays: {len(cohort) * expected_rays_per_lesion}"
    )

    ray_rows = []
    reconstruction_failures = []

    for li, row in cohort.reset_index(drop=True).iterrows():
        try:
            lesion_mask, centroid_vox, target_world, surface_world = (
                reconstruct_lesion(
                    row,
                    reference_img,
                )
            )
        except Exception as exc:
            reconstruction_failures.append({
                "case_id": str(row["case_id"]),
                "lesion_id": str(row["lesion_id"]),
                "error": repr(exc),
            })
            print(
                f"Phase 2A lesion reconstruction FAILED: "
                f"{row['lesion_id']} -> {exc!r}",
                flush=True,
            )
            continue

        for _, vr in variants.iterrows():
            d = direction_vector(
                vr["azimuth_deg"],
                vr["elevation_deg"],
                vr["side"],
            )
            source_world = (
                np.asarray(pontine_center_world)
                + SOURCE_RADIUS_MM * d
            )

            result = evaluate_ray(
                lesion_mask=lesion_mask,
                target_world=target_world,
                surface_world=surface_world,
                pontine_center_world=pontine_center_world,
                source_world=source_world,
                brain_support=brain_support,
                cerebellum=cerebellum,
                brainstem=brainstem,
                brainstem_distance=brainstem_distance,
                pontine_distance=pontine_distance,
                inv_affine=inv_affine,
            )

            rr = {
                "case_id": str(row["case_id"]),
                "lesion_id": str(row["lesion_id"]),
                "component_rank_by_core_volume": int(
                    row["component_rank_by_core_volume"]
                ),
                "core_volume_cm3": float(row["core_volume_cm3"]),
                "target_world_R_mm": float(target_world[0]),
                "target_world_A_mm": float(target_world[1]),
                "target_world_S_mm": float(target_world[2]),
                "approach_family": str(vr["approach_family"]),
                "side": str(vr["side"]),
                "azimuth_deg": float(vr["azimuth_deg"]),
                "elevation_deg": float(vr["elevation_deg"]),
                "azimuth_offset_deg": float(vr["azimuth_offset_deg"]),
                "elevation_offset_deg": float(vr["elevation_offset_deg"]),
                "canonical_ray": bool(vr["canonical_ray"]),
                "source_world_R_mm": float(source_world[0]),
                "source_world_A_mm": float(source_world[1]),
                "source_world_S_mm": float(source_world[2]),
            }
            rr.update(result)
            ray_rows.append(rr)

        del lesion_mask, surface_world
        gc.collect()

        if (li + 1) == 1 or (li + 1) % 10 == 0 or (li + 1) == len(cohort):
            ok_so_far = sum(
                1 for x in ray_rows
                if x.get("ray_status") == "OK"
            )
            print(
                f"Phase 2A: {li+1}/{len(cohort)} lesions | "
                f"rays={len(ray_rows)} | OK={ok_so_far}",
                flush=True,
            )

    ray_df = pd.DataFrame(ray_rows)
    recon_fail_df = pd.DataFrame(reconstruction_failures)

    ray_csv = outdir / "phase2a_all_ray_metrics.csv"
    ray_df.to_csv(ray_csv, index=False)

    recon_csv = outdir / "phase2a_lesion_reconstruction_failures.csv"
    recon_fail_df.to_csv(recon_csv, index=False)

    ray_failures = ray_df[
        ray_df["ray_status"] != "OK"
    ].copy()
    ray_fail_csv = outdir / "phase2a_ray_failures.csv"
    ray_failures.to_csv(ray_fail_csv, index=False)

    approach_summary = summarize_variants(ray_df)
    approach_csv = outdir / "phase2a_approach_side_summary.csv"
    approach_summary.to_csv(approach_csv, index=False)

    # Methods/provenance JSON.
    methods = {
        "phase": "2A",
        "construct": (
            "raw geometric approach-family corridor model; "
            "no clinical safety ranking"
        ),
        "source_radius_mm": SOURCE_RADIUS_MM,
        "ray_step_mm": RAY_STEP_MM,
        "coordinate_system": "canonical RAS+",
        "approaches": APPROACHES,
        "metrics": METRICS,
        "analysis_cohort_csv": str(
            inp["phase1c_dir"]
            / "phase1c_CORRIDOR_MODEL_ELIGIBLE.csv"
        ),
        "reference_t1c": str(inp["reference_t1c"]),
        "sri24_anatomy": str(inp["anatomy_path"]),
        "lpba40_label_map": str(inp["label_path"]),
        "brainstem_mask": str(inp["brainstem_path"]),
        "pontine_surrogate_mask": str(inp["pontine_path"]),
        "expected_lesions_from_phase1c": 156,
        "expected_cases_from_phase1c": 155,
        "expected_rays_per_lesion": expected_rays_per_lesion,
        "expected_canonical_rays_per_lesion": 7,
        "notes": [
            "Virtual entry is first SRI24 brain-support intersection from source toward tumor centroid.",
            "No bone, carotid, venous sinus, cranial nerve, labyrinth, or clinical outcome model is included.",
            "No composite best/safest-approach score is generated.",
        ],
    }
    methods_path = outdir / "phase2a_methods_definition.json"
    methods_path.write_text(
        json.dumps(methods, indent=2),
        encoding="utf-8",
    )

    canonical = ray_df[
        ray_df["canonical_ray"].astype(bool)
    ].copy()
    canonical_ok = canonical[
        canonical["ray_status"] == "OK"
    ].copy()

    qc_rows = choose_qc_cases(
        cohort,
        canonical_ok,
        n=12,
    )
    qc_pdf = outdir / "PCM_PHASE2A_CORRIDOR_QC.pdf"
    make_qc_pdf(
        qc_rows,
        ray_df,
        anatomy,
        reference_img,
        brainstem,
        pontine,
        qc_pdf,
    )

    expected_total = len(cohort) * expected_rays_per_lesion
    expected_canonical = len(cohort) * 7
    n_ok = int(np.sum(ray_df["ray_status"] == "OK"))
    n_canonical_ok = int(
        np.sum(
            ray_df["canonical_ray"].astype(bool)
            & (ray_df["ray_status"] == "OK")
        )
    )

    canonical_failure_counts = (
        canonical[canonical["ray_status"] != "OK"]
        .groupby(
            ["approach_family", "side", "ray_status"]
        )
        .size()
        .to_dict()
    )

    summary = f"""PCM PHASE 2A — GEOMETRIC CORRIDOR MODEL
=======================================
Analysis cohort lesions: {len(cohort)}
Analysis cohort cases: {cohort['case_id'].nunique()}

Lesion reconstruction failures: {len(recon_fail_df)}

Approach-side canonical rays per lesion: 7
Total perturbation + canonical rays per lesion: {expected_rays_per_lesion}

Expected total rays: {expected_total}
Generated total rays: {len(ray_df)}
Successful total rays: {n_ok}
Total-ray success fraction: {n_ok / len(ray_df) if len(ray_df) else float('nan'):.4f}

Expected canonical rays: {expected_canonical}
Successful canonical rays: {n_canonical_ok}
Canonical-ray success fraction: {n_canonical_ok / expected_canonical if expected_canonical else float('nan'):.4f}

Canonical failure counts:
{canonical_failure_counts}

IMPORTANT INTERPRETATION
------------------------
Phase 2A reports raw geometric corridor metrics only.
It does NOT identify a safest, optimal, or preferred surgical approach.
It does NOT model bone drilling, vessels, venous sinuses, cranial nerves,
labyrinth/cochlea, patient-specific dural attachment, complications, or outcomes.

Primary outputs:
- {ray_csv}
- {approach_csv}
- {ray_fail_csv}
- {recon_csv}
- {methods_path}
- {qc_pdf}
"""
    summary_path = outdir / "phase2a_summary.txt"
    summary_path.write_text(
        summary,
        encoding="utf-8",
    )

    print()
    print(summary)


if __name__ == "__main__":
    main()
