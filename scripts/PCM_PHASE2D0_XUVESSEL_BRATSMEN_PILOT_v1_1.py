#!/usr/bin/env python3
"""
PCM_PHASE2D0_XUVESSEL_BRATSMEN_PILOT_v1_0.py

Phase 2D.0 v1.1: compatibility gate for patient-specific intracranial artery
segmentation from BraTS-MEN T1c using the released Xuvessel-Net model.

This is intentionally a PILOT/QC phase. It does not alter the locked primary
geometric analysis and does not generate inferential vascular results.

Subcommands:
  stage  - discover the locked Phase 2A cohort, choose 12 deterministic pilot
           lesions, locate BraTS-MEN T1c/seg files, apply the preprocessing
           reported by Chen et al. as closely as publicly specified, and create
           nnU-Net imagesTs inputs.
  qc     - inspect Xuvessel predictions, compute objective mask QC metrics,
           and render lesion-centered tri-planar overlays.

Scientific constraints:
- Xuvessel output labels are NOT assigned artery names in this script.
  Primary pilot QC uses any predicted arterial voxel (label > 0).
- No patient-specific vascular risk or approach superiority is inferred.
- Manual visual QC is required before any full-cohort analysis.
"""

from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil
import os

import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage
from skimage import exposure
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

PILOT_N = 12
LABEL_MAX_EXPECTED = 6


def stable_hash(s):
    return int(hashlib.sha256(str(s).encode("utf-8")).hexdigest()[:16], 16)


def parse_case_id(lesion_id):
    s = str(lesion_id)
    m = re.match(r"(.+)_L\d+$", s)
    return m.group(1) if m else s


def parse_lesion_rank(lesion_id):
    m = re.search(r"_L(\d+)$", str(lesion_id))
    return int(m.group(1)) if m else None


def read_table_sources(project_root):
    """Yield (source_name, dataframe) from tabular files and CSV/TSV members in ZIPs."""
    import io
    import zipfile

    exts = {".csv", ".tsv", ".txt", ".xlsx", ".xls", ".parquet"}
    for p in project_root.rglob("*"):
        if not p.is_file():
            continue
        low = str(p).lower()
        # Skip our own newly generated Phase 2D outputs during discovery.
        if "phase2d0_xuvessel_pilot" in low:
            continue
        try:
            if p.suffix.lower() == ".csv":
                yield str(p), pd.read_csv(p)
            elif p.suffix.lower() == ".tsv":
                yield str(p), pd.read_csv(p, sep="\t")
            elif p.suffix.lower() in {".xlsx", ".xls"}:
                xls = pd.ExcelFile(p)
                for sh in xls.sheet_names:
                    try:
                        yield f"{p}::{sh}", pd.read_excel(p, sheet_name=sh)
                    except Exception:
                        pass
            elif p.suffix.lower() == ".parquet":
                try:
                    yield str(p), pd.read_parquet(p)
                except Exception:
                    pass
            elif p.suffix.lower() == ".zip":
                try:
                    with zipfile.ZipFile(p) as z:
                        for nm in z.namelist():
                            lnm = nm.lower()
                            if lnm.endswith(".csv"):
                                try:
                                    yield f"{p}::{nm}", pd.read_csv(io.BytesIO(z.read(nm)))
                                except Exception:
                                    pass
                            elif lnm.endswith(".tsv"):
                                try:
                                    yield f"{p}::{nm}", pd.read_csv(io.BytesIO(z.read(nm)), sep="\t")
                                except Exception:
                                    pass
                except Exception:
                    pass
        except Exception:
            continue


def _norm_col(c):
    return re.sub(r"[^a-z0-9]+", "", str(c).lower())


def _truthy(s):
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce").fillna(0) != 0
    v = s.astype(str).str.strip().str.lower()
    return v.isin({"1","true","yes","y","eligible","include","included","pass","primary"}) | \
           v.str.contains(r"\beligible\b|\bprimary\b", regex=True, na=False)


def _detect_lesion_case_rank(df):
    """Return dataframe with lesion_id/case_id, or None."""
    if df is None or len(df) == 0:
        return None

    cols = list(df.columns)

    # 1) Any column whose VALUES already look like locked lesion IDs.
    lesion_re = re.compile(r"BraTS-MEN-\d+-\d+_L\d+", re.I)
    direct_candidates = []
    for c in cols:
        s = df[c].dropna().astype(str)
        if len(s) == 0:
            continue
        frac = s.str.match(lesion_re).mean()
        name = _norm_col(c)
        score = frac * 100
        if "lesion" in name:
            score += 20
        if name in {"lesionid","lesionuid","lesioncomponentid","componentlesionid"}:
            score += 30
        if frac >= 0.50:
            direct_candidates.append((score, c))
    if direct_candidates:
        _, c = sorted(direct_candidates, reverse=True)[0]
        out = df.copy()
        out["lesion_id"] = out[c].astype(str)
        out = out[out["lesion_id"].str.match(lesion_re, na=False)].copy()
        out["case_id"] = out["lesion_id"].map(parse_case_id)
        return out

    # 2) Construct lesion_id from a BraTS case column + component rank.
    case_re = re.compile(r"BraTS-MEN-\d+-\d+", re.I)
    case_candidates = []
    for c in cols:
        s = df[c].dropna().astype(str)
        if len(s) == 0:
            continue
        frac = s.str.match(case_re).mean()
        name = _norm_col(c)
        score = frac * 100 + (30 if "case" in name else 0)
        if frac >= 0.50:
            case_candidates.append((score, c))
    if not case_candidates:
        return None
    _, case_col = sorted(case_candidates, reverse=True)[0]

    rank_candidates = []
    for c in cols:
        name = _norm_col(c)
        if any(k in name for k in [
            "componentrankbycorevolume","componentrank","lesionrank",
            "componentnumber","lesionnumber","rank"
        ]):
            vals = pd.to_numeric(df[c], errors="coerce")
            valid = vals.notna() & (vals >= 1) & (vals <= 99)
            if valid.mean() >= 0.50:
                rank_candidates.append((valid.mean(), c))
    if not rank_candidates:
        return None
    _, rank_col = sorted(rank_candidates, reverse=True)[0]

    out = df.copy()
    out["case_id"] = out[case_col].astype(str)
    ranks = pd.to_numeric(out[rank_col], errors="coerce")
    out = out[ranks.notna()].copy()
    ranks = pd.to_numeric(out[rank_col], errors="coerce").astype(int)
    out["lesion_id"] = out["case_id"] + "_L" + ranks.map(lambda x: f"{x:02d}")
    out = out[out["case_id"].str.match(case_re, na=False)]
    return out


def _find_volume_col(df):
    preferred = [
        "corevolumecm3", "tumorcorevolumecm3", "lesionvolumecm3",
        "volumecm3", "corevolume"
    ]
    bynorm = {_norm_col(c): c for c in df.columns}
    for k in preferred:
        if k in bynorm:
            return bynorm[k]
    for c in df.columns:
        n = _norm_col(c)
        if "volume" in n and ("core" in n or "lesion" in n or "tumor" in n):
            return c
    return None


def _candidate_subsets(source, t):
    """Yield (score, selector, subset) candidates that reproduce 156 lesions / 155 cases."""
    out = []
    pathlow = source.lower()

    def consider(sub, selector, bonus=0):
        if sub is None or len(sub) == 0:
            return
        u = sub[["lesion_id","case_id"]].drop_duplicates()
        nl = u["lesion_id"].nunique()
        nc = u["case_id"].nunique()
        if nl == 156 and nc == 155:
            score = 100 + bonus
            if "phase2a" in pathlow:
                score += 80
            if "corridor" in pathlow:
                score += 40
            if "phase1c" in pathlow or "objective_cohort" in pathlow:
                score += 30
            out.append((score, selector, sub))

    consider(t, "whole_table", 10)

    volcol = _find_volume_col(t)
    vol = pd.to_numeric(t[volcol], errors="coerce") if volcol else None

    # Explicit corridor/Phase 2 eligibility flags.
    for c in t.columns:
        n = _norm_col(c)
        if any(k in n for k in ["eligible","eligibility","include","status","cohort","primary","phase2"]):
            mask = _truthy(t[c])
            if any(k in n for k in ["corridor","phase2","model","eligible"]):
                consider(t[mask], f"{c}=truthy", 35)
            # Primary phenotype + locked 0.50 cm3 threshold.
            if "primary" in n and vol is not None:
                consider(t[mask & (vol >= 0.50)], f"{c}=truthy AND {volcol}>=0.50", 50)

            # String statuses may contain PRIMARY among other status words.
            if not pd.api.types.is_numeric_dtype(t[c]):
                sval = t[c].astype(str)
                pmask = sval.str.contains("PRIMARY", case=False, na=False)
                if vol is not None:
                    consider(t[pmask & (vol >= 0.50)], f"{c} contains PRIMARY AND {volcol}>=0.50", 50)
                consider(t[pmask], f"{c} contains PRIMARY", 20)

    # A primary-only table of 176 lesions filtered by the locked volume threshold.
    if t["lesion_id"].nunique() == 176 and vol is not None:
        consider(t[vol >= 0.50], f"176-lesion table AND {volcol}>=0.50", 45)

    return out


def discover_phase2a_lesions(project_root):
    """
    Recover the exact locked 156-lesion / 155-case Phase 2A cohort without
    assuming a particular filename or the literal column name `lesion_id`.
    """
    candidates = []
    audit_rows = []

    for source, raw in read_table_sources(project_root):
        try:
            t = _detect_lesion_case_rank(raw)
        except Exception as exc:
            audit_rows.append({
                "source": source, "status": "ID_PARSE_ERROR",
                "detail": repr(exc)
            })
            continue
        if t is None or len(t) == 0:
            continue

        nl = int(t["lesion_id"].nunique())
        nc = int(t["case_id"].nunique())
        audit_rows.append({
            "source": source, "status": "PARSED",
            "rows": len(t), "unique_lesions": nl, "unique_cases": nc,
            "columns": "|".join(map(str, raw.columns[:80]))
        })

        for score, selector, sub in _candidate_subsets(source, t):
            u = sub.drop_duplicates("lesion_id").copy()
            candidates.append((score, source, selector, u))

    audit_path = project_root / "derived" / "vascular_rescue" / "phase2d0_cohort_discovery_audit.csv"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit_rows).to_csv(audit_path, index=False)

    if not candidates:
        raise RuntimeError(
            "Could not reconstruct the locked 156-lesion / 155-case Phase 2A cohort. "
            f"Discovery audit written to: {audit_path}"
        )

    candidates.sort(key=lambda x: x[0], reverse=True)
    score, source, selector, best = candidates[0]

    # Record every exact candidate so the selected source is transparent.
    cand_rows = []
    for sc, src, sel, sub in candidates:
        cand_rows.append({
            "score": sc, "source": src, "selector": sel,
            "unique_lesions": sub["lesion_id"].nunique(),
            "unique_cases": sub["case_id"].nunique()
        })
    pd.DataFrame(cand_rows).to_csv(
        audit_path.with_name("phase2d0_exact_cohort_candidates.csv"), index=False
    )

    lesions = best[["lesion_id","case_id"]].drop_duplicates().copy()

    # Carry useful stratification fields where present.
    volcol = _find_volume_col(best)
    if volcol:
        tmp = best[["lesion_id", volcol]].drop_duplicates("lesion_id")
        tmp = tmp.rename(columns={volcol: "volume_cm3"})
        lesions = lesions.merge(tmp, on="lesion_id", how="left")

    for c in best.columns:
        n = _norm_col(c)
        if n in {"centroidrmm","tumorcentroidrmm","centroidworldxmm","centroidxmm"}:
            tmp = best[["lesion_id", c]].drop_duplicates("lesion_id")
            tmp = tmp.rename(columns={c: "centroid_r_mm"})
            lesions = lesions.merge(tmp, on="lesion_id", how="left")
            break

    if lesions["lesion_id"].nunique() != 156 or lesions["case_id"].nunique() != 155:
        raise RuntimeError("Internal cohort gate failed after discovery.")

    # Return a minimal source table as third object for backward compatibility.
    return lesions, Path(str(source).split("::")[0]), best

def choose_pilot(lesions, n=PILOT_N):
    x = lesions.copy()
    x["lesion_id"] = x["lesion_id"].astype(str)
    x["case_id"] = x["case_id"].astype(str)
    x = x.sort_values("lesion_id").drop_duplicates("case_id", keep="first")

    if "volume_cm3" in x.columns and x["volume_cm3"].notna().sum() >= n:
        q = pd.qcut(x["volume_cm3"].rank(method="first"), 4, labels=False, duplicates="drop")
        x["_stratum"] = q.astype("Int64").astype(str)
        if "centroid_r_mm" in x.columns and x["centroid_r_mm"].notna().sum() >= n:
            lat = pd.cut(
                x["centroid_r_mm"],
                bins=[-np.inf, -5, 5, np.inf],
                labels=["L", "M", "R"],
            ).astype(str)
            x["_stratum"] = x["_stratum"] + "_" + lat
    else:
        x["_stratum"] = "all"

    x["_hash"] = x["lesion_id"].map(stable_hash)
    picked = []
    groups = list(x.groupby("_stratum", dropna=False))
    groups.sort(key=lambda kv: str(kv[0]))

    ptr = {str(k): 0 for k, _ in groups}
    sorted_groups = {str(k): g.sort_values("_hash").reset_index(drop=True) for k, g in groups}
    while len(picked) < min(n, len(x)):
        progressed = False
        for key in sorted(sorted_groups):
            g = sorted_groups[key]
            i = ptr[key]
            if i < len(g):
                picked.append(g.iloc[i])
                ptr[key] += 1
                progressed = True
                if len(picked) >= n:
                    break
        if not progressed:
            break

    out = pd.DataFrame(picked)
    for c in ["_stratum", "_hash"]:
        if c in out.columns:
            out = out.drop(columns=c)
    return out.reset_index(drop=True)


def parse_filename_case(name):
    s = name
    for suf in [".nii.gz", ".nii"]:
        if s.lower().endswith(suf):
            s = s[:-len(suf)]
            break
    s = re.sub(r"[-_](t1c|t1ce|t1gd|seg)$", "", s, flags=re.I)
    return s


def build_nifti_index(project_root):
    t1c = {}
    seg = {}
    for p in project_root.rglob("*.nii*"):
        lowpath = str(p).lower()
        name = p.name.lower()
        if "/derived/" in lowpath or "/atlases/" in lowpath:
            continue
        if any(tok in name for tok in ["t1c", "t1ce", "t1gd"]):
            t1c.setdefault(parse_filename_case(p.name), []).append(p)
        if "seg" in name:
            seg.setdefault(parse_filename_case(p.name), []).append(p)
    return t1c, seg


def resolve_by_case(index, case_id):
    exact = index.get(case_id, [])
    if len(exact) == 1:
        return exact[0]
    hits = []
    for k, vals in index.items():
        if k == case_id or k.startswith(case_id) or case_id.startswith(k):
            hits.extend(vals)
    hits = list(dict.fromkeys(hits))
    return hits[0] if len(hits) == 1 else None


def paperlike_preprocess_t1c(img):
    data = img.get_fdata(dtype=np.float32)
    finite = np.isfinite(data)
    brain = finite & (data != 0)
    if brain.sum() < 1000:
        brain = finite
    vals = data[brain]
    lo = float(np.min(vals))
    hi = float(np.max(vals))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise RuntimeError("Invalid T1c intensity range.")

    scaled = np.zeros_like(data, dtype=np.float32)
    scaled[brain] = (data[brain] - lo) / (hi - lo)
    scaled = np.clip(scaled, 0, 1)

    # The paper reports [0,1] normalization, scaling to [0,255], and CLAHE.
    # Public methods do not specify the CLAHE tile/kernel parameters.
    # This pilot uses documented scikit-image 3D adaptive equalization defaults.
    clahe = exposure.equalize_adapthist(scaled, clip_limit=0.01, nbins=256)
    clahe = (clahe * 255.0).astype(np.float32)
    clahe[~brain] = 0.0
    return nib.Nifti1Image(clahe, img.affine, img.header)


def stage(args):
    project_root = Path(args.project_root).expanduser().resolve()
    out = project_root / "derived" / "vascular_rescue" / "phase2d0_xuvessel_pilot"
    images = out / "imagesTs"
    originals = out / "original_t1c"
    seglinks = out / "segmentations"
    for d in [out, images, originals, seglinks]:
        d.mkdir(parents=True, exist_ok=True)

    lesions, source_csv, phase2a = discover_phase2a_lesions(project_root)
    pilot = choose_pilot(lesions, args.n)
    t1c_idx, seg_idx = build_nifti_index(project_root)

    rows = []
    missing = []
    for i, row in pilot.iterrows():
        lesion_id = str(row["lesion_id"])
        case_id = str(row["case_id"])
        t1c = resolve_by_case(t1c_idx, case_id)
        seg = resolve_by_case(seg_idx, case_id)
        if t1c is None or seg is None:
            missing.append((lesion_id, case_id, str(t1c), str(seg)))
            continue

        sid = f"PCM2D{i+1:04d}"
        out_img = images / f"{sid}_0000.nii.gz"
        raw_link = originals / f"{sid}_T1C_ORIGINAL.nii.gz"
        seg_link = seglinks / f"{sid}_SEG.nii.gz"

        img = nib.load(str(t1c))
        pp = paperlike_preprocess_t1c(img)
        nib.save(pp, str(out_img))

        for src, dst in [(t1c, raw_link), (seg, seg_link)]:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            try:
                dst.symlink_to(Path(src).resolve())
            except Exception:
                shutil.copy2(src, dst)

        outrow = {
            "sample_id": sid,
            "lesion_id": lesion_id,
            "case_id": case_id,
            "lesion_rank": parse_lesion_rank(lesion_id),
            "t1c_original": str(Path(t1c).resolve()),
            "seg_original": str(Path(seg).resolve()),
            "xuvessel_input": str(out_img.resolve()),
        }
        for c in ["volume_cm3", "centroid_r_mm"]:
            if c in row.index:
                outrow[c] = row[c]
        rows.append(outrow)

    manifest = pd.DataFrame(rows)
    manifest_path = out / "phase2d0_pilot_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    discovery = {
        "phase2a_source_table": str(source_csv),
        "phase2a_unique_lesions": int(lesions["lesion_id"].nunique()),
        "pilot_requested": int(args.n),
        "pilot_staged": int(len(manifest)),
        "missing": missing,
        "preprocessing": {
            "intensity": "min-max within nonzero brain -> [0,1] -> CLAHE -> [0,255]",
            "clahe_implementation": "skimage.exposure.equalize_adapthist 3D",
            "clip_limit": 0.01,
            "nbins": 256,
            "note": "Public paper specifies CLAHE but not tile/kernel parameters; this is a compatibility-pilot assumption."
        }
    }
    (out / "phase2d0_stage_discovery.json").write_text(json.dumps(discovery, indent=2))

    if len(manifest) < max(8, int(args.n * 0.8)):
        raise RuntimeError(f"Only staged {len(manifest)}/{args.n} pilot cases. See {manifest_path}")

    print("PHASE 2D.0 STAGE PASS")
    print(f"Phase 2A lesion cohort: {lesions['lesion_id'].nunique()}")
    print(f"Pilot staged: {len(manifest)}/{args.n}")
    print(f"Manifest: {manifest_path}")
    print(f"nnU-Net input: {images}")


def component_for_lesion(seg_img, lesion_rank):
    seg = np.asarray(seg_img.dataobj)
    core = np.isin(seg, [1, 3])
    lab, n = ndimage.label(core)
    if n == 0:
        raise RuntimeError("No tumor-core components.")
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    order = ids[np.argsort(counts)[::-1]]
    if lesion_rank is None or lesion_rank < 1 or lesion_rank > len(order):
        lesion_rank = 1
    return lab == int(order[lesion_rank - 1])


def world_centroid(mask, affine):
    ijk = np.argwhere(mask)
    if len(ijk) == 0:
        return np.array([np.nan, np.nan, np.nan])
    return nib.affines.apply_affine(affine, ijk.mean(axis=0))


def sample_slice(arr, center_ijk, axis):
    idx = int(np.clip(round(center_ijk[axis]), 0, arr.shape[axis]-1))
    if axis == 0:
        return arr[idx, :, :].T
    if axis == 1:
        return arr[:, idx, :].T
    return arr[:, :, idx].T


def qc(args):
    project_root = Path(args.project_root).expanduser().resolve()
    out = project_root / "derived" / "vascular_rescue" / "phase2d0_xuvessel_pilot"
    manifest_path = out / "phase2d0_pilot_manifest.csv"
    pred_dir = Path(args.predictions).expanduser().resolve() if args.predictions else out / "predictions"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = pd.read_csv(manifest_path)

    qc_rows = []
    pdf_path = out / "PCM_PHASE2D0_XUVESSEL_PILOT_QC.pdf"
    png_dir = out / "qc_overlays"
    png_dir.mkdir(exist_ok=True)

    with PdfPages(pdf_path) as pdf:
        for _, row in manifest.iterrows():
            sid = str(row["sample_id"])
            pred = pred_dir / f"{sid}.nii.gz"
            if not pred.exists():
                pred = pred_dir / f"{sid}_0000.nii.gz"
            if not pred.exists():
                qc_rows.append({
                    "sample_id": sid, "lesion_id": row["lesion_id"],
                    "prediction_present": False
                })
                continue

            t1_img = nib.as_closest_canonical(nib.load(str(row["t1c_original"])))
            seg_img = nib.as_closest_canonical(nib.load(str(row["seg_original"])))
            pred_img = nib.as_closest_canonical(nib.load(str(pred)))

            if t1_img.shape != pred_img.shape:
                raise RuntimeError(f"{sid}: prediction shape {pred_img.shape} != T1c shape {t1_img.shape}")

            t1 = t1_img.get_fdata(dtype=np.float32)
            pred_data = np.asarray(pred_img.dataobj)
            unique_labels = sorted(int(x) for x in np.unique(pred_data))
            labels_valid = all(0 <= x <= LABEL_MAX_EXPECTED for x in unique_labels)
            vessel = pred_data > 0
            brain = t1 != 0
            in_brain_fraction = float((vessel & brain).sum() / max(1, vessel.sum()))

            rank = int(row["lesion_rank"]) if pd.notna(row.get("lesion_rank", np.nan)) else 1
            lesion_mask = component_for_lesion(seg_img, rank)
            cworld = world_centroid(lesion_mask, seg_img.affine)
            cijk = nib.affines.apply_affine(np.linalg.inv(t1_img.affine), cworld)

            zooms = np.array(pred_img.header.get_zooms()[:3], dtype=float)
            dt = ndimage.distance_transform_edt(~vessel, sampling=zooms)
            tumor_min_vessel_mm = float(np.min(dt[lesion_mask])) if lesion_mask.any() and vessel.any() else np.nan

            labeled, ncomp = ndimage.label(vessel, structure=np.ones((3,3,3), dtype=np.uint8))
            comp_sizes = np.bincount(labeled.ravel())[1:] if ncomp else np.array([], dtype=int)
            largest_comp_vox = int(comp_sizes.max()) if len(comp_sizes) else 0

            row_out = {
                "sample_id": sid,
                "lesion_id": row["lesion_id"],
                "case_id": row["case_id"],
                "prediction_present": True,
                "labels_valid_0_to_6": labels_valid,
                "unique_labels": ",".join(map(str, unique_labels)),
                "vessel_voxels": int(vessel.sum()),
                "vessel_in_brain_fraction": in_brain_fraction,
                "connected_components": int(ncomp),
                "largest_component_voxels": largest_comp_vox,
                "tumor_to_predicted_vessel_min_mm": tumor_min_vessel_mm,
            }
            for lab in range(1, LABEL_MAX_EXPECTED + 1):
                row_out[f"class_{lab}_voxels"] = int((pred_data == lab).sum())
            qc_rows.append(row_out)

            fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
            names = ["Sagittal", "Coronal", "Axial"]
            for ax, axis, nm in zip(axes, [0,1,2], names):
                img_sl = sample_slice(t1, cijk, axis)
                tum_sl = sample_slice(lesion_mask.astype(float), cijk, axis)
                ves_sl = sample_slice(vessel.astype(float), cijk, axis)
                vals = img_sl[np.isfinite(img_sl)]
                lo, hi = np.percentile(vals, [2, 98]) if len(vals) else (0,1)
                ax.imshow(img_sl, cmap="gray", origin="lower", vmin=lo, vmax=hi)
                if np.any(tum_sl):
                    ax.contour(tum_sl, levels=[0.5], linewidths=1.0)
                if np.any(ves_sl):
                    ax.contour(ves_sl, levels=[0.5], linewidths=0.7)
                ax.set_title(nm)
                ax.axis("off")
            fig.suptitle(
                f"{sid} | {row['lesion_id']} | vessel vox={int(vessel.sum())} | "
                f"tumor-vessel min={tumor_min_vessel_mm:.1f} mm"
            )
            fig.tight_layout(rect=[0,0,1,0.90])
            fig.savefig(png_dir / f"{sid}_overlay.png", dpi=180)
            pdf.savefig(fig)
            plt.close(fig)

    qcdf = pd.DataFrame(qc_rows)
    qc_csv = out / "phase2d0_xuvessel_qc_metrics.csv"
    qcdf.to_csv(qc_csv, index=False)

    present = qcdf.get("prediction_present", pd.Series(dtype=bool)).fillna(False)
    n_present = int(present.sum())
    sub = qcdf[present].copy() if len(qcdf) else pd.DataFrame()
    objective_pass = (
        n_present >= max(8, int(0.8 * len(manifest))) and
        len(sub) > 0 and
        sub["labels_valid_0_to_6"].fillna(False).all() and
        (sub["vessel_voxels"].fillna(0) > 0).all() and
        (sub["vessel_in_brain_fraction"].fillna(0) >= 0.90).mean() >= 0.80
    )

    summary = f"""PCM PHASE 2D.0 XUVESSEL-BRATSMEN PILOT
========================================
Pilot staged: {len(manifest)}
Predictions present: {n_present}
Objective technical gate: {'PASS_CANDIDATE' if objective_pass else 'REVIEW_REQUIRED'}

This gate is NOT final acceptance.
Manual visual review of the tri-planar overlays is mandatory before
expanding vessel inference to the full 156-lesion cohort.

Primary pilot interpretation:
- Xuvessel labels are treated only as arterial voxels (label > 0).
- No vessel-name mapping is assumed.
- No clinical vascular-risk inference is made.
- Tumor-to-vessel distances are compatibility/QC metrics only.
"""
    summary_path = out / "phase2d0_xuvessel_qc_summary.txt"
    summary_path.write_text(summary)
    print(summary)
    print(f"QC CSV: {qc_csv}")
    print(f"QC PDF: {pdf_path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("stage")
    s.add_argument("--project-root", required=True)
    s.add_argument("--n", type=int, default=PILOT_N)

    q = sub.add_parser("qc")
    q.add_argument("--project-root", required=True)
    q.add_argument("--predictions", required=False)

    args = ap.parse_args()
    if args.cmd == "stage":
        stage(args)
    elif args.cmd == "qc":
        qc(args)


if __name__ == "__main__":
    main()
