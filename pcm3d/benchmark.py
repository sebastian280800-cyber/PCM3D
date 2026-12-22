"""Exercise unmodified Phase 2A and 2E4B functions on a voxelized digital phantom."""

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from demo import phantom

from . import ROOT
from .audit import require, verify_files


def module(filename):
    spec = spec_from_file_location("pcm_geometry_fixture", ROOT / "scripts" / filename)
    m = module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def grid():
    # Voxel centres in world RAS, with 1 mm isotropic sampling.
    x, y, z = np.ogrid[-56:57, -48:49, -40:41]
    affine = np.eye(4)
    affine[:3, 3] = [-56, -48, -40]

    def voxels(shape):
        return (
            sum(
                ((v - c) / r) ** 2
                for v, c, r in zip((x, y, z), shape.center, shape.radii)
            )
            <= 1.0
        )

    return affine, voxels(phantom.SHELL), voxels(phantom.TARGET), voxels(phantom.INSERT)


def run(out):
    verify_files()
    out = Path(out)
    geometry = module("PCM_PHASE2A_CORRIDOR_MODEL_v1_0.py")
    anatomy = module("PCM_PHASE2E4B_ATLAS_MRI_CONCORDANCE_v1_1.py")
    affine, shell, target, insert = grid()
    reference = nib.Nifti1Image(shell.astype("uint8"), affine)
    with TemporaryDirectory() as tmp:
        seg = Path(tmp) / "phantom.nii.gz"
        nib.save(nib.Nifti1Image(target.astype("uint8") * 3, affine), seg)
        row = {"seg_path": seg, "component_rank_by_core_volume": 1}
        mask, _, center, surface = geometry.reconstruct_lesion(row, reference)
        _, labels = anatomy.canonical(seg, reference)
        cc, components = anatomy.components(labels)
        require(
            len(components) == 1 and np.array_equal(cc == components[0][0], mask),
            "Phase 2A and 2E4B disagree about the synthetic target",
        )
    require(
        np.array_equal(mask, target) and np.allclose(center, phantom.TARGET.center),
        "Target mismatch",
    )
    anchor = np.array(phantom.INSERT.center, dtype=float)
    distance = distance_transform_edt(~insert).astype("float32")
    inv = np.linalg.inv(affine)

    def evaluate(source):
        return geometry.evaluate_ray(
            lesion_mask=target,
            target_world=center,
            surface_world=surface,
            pontine_center_world=anchor,
            source_world=source,
            brain_support=shell,
            cerebellum=np.zeros_like(shell),
            brainstem=insert,
            brainstem_distance=distance,
            pontine_distance=distance,
            inv_affine=inv,
        )

    # Same sphere of sources as in the historical code, centred at the mock anchor.
    variants = geometry.approach_variants()
    require(
        len(variants) == 63 and variants.canonical_ray.sum() == 7,
        "Unexpected angular sweep",
    )
    records = []
    for v in variants.to_dict("records"):
        u = geometry.direction_vector(v["azimuth_deg"], v["elevation_deg"], v["side"])
        result = evaluate(anchor + geometry.SOURCE_RADIUS_MM * u)
        require(result["ray_status"] == "OK", f"Failed direction {v}")
        records.append({**v, **result})
    rays = pd.DataFrame(records)
    require(
        np.isfinite(rays[geometry.METRICS].to_numpy()).all(), "Nonfinite phantom metric"
    )

    # A second, target-centred sweep matches the independent analytic benchmark.
    comparisons = []
    for r in phantom.sweep():
        u = np.array(phantom.direction(r["bearing_deg"], r["elevation_deg"]))
        result = evaluate(center + geometry.SOURCE_RADIUS_MM * u)
        require(result["ray_status"] == "OK", "Failed matched ray")
        depth = result["intracranial_depth_mm"]
        length = result["brainstem_intersection_length_mm"]
        comparisons.append(
            {
                **r,
                "phase2a_depth_mm": depth,
                "phase2a_insert_mm": length,
                "depth_abs_error_mm": abs(depth - r["depth_mm"]),
                "insert_abs_error_mm": abs(length - r["insert_mm"]),
            }
        )
    matched = pd.DataFrame(comparisons)
    shifted = np.roll(insert, 2, axis=0)
    stats = anatomy.concord(insert, shifted, affine)
    require(np.isclose(stats["centroid_offset_mm"], 2.0), "Translation mismatch")
    summary = {
        "synthetic": True,
        "voxel_size_mm": 1,
        "phase2a_directions": len(rays),
        "canonical": int(rays.canonical_ray.sum()),
        "matched_directions": len(matched),
        "target_voxels": int(target.sum()),
        "translated_insert_dice": stats["dice"],
        "translation_mm": stats["centroid_offset_mm"],
        "max_depth_error_mm": float(matched.depth_abs_error_mm.max()),
        "max_insert_error_mm": float(matched.insert_abs_error_mm.max()),
    }
    out.mkdir(exist_ok=True, parents=True)
    rays.to_csv(out / "phase2a_synthetic.csv", index=False)
    matched.to_csv(out / "analytic_comparison.csv", index=False)
    (out / "benchmark.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary
