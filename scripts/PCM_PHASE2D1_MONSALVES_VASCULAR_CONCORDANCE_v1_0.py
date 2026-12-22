#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, re
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.processing import resample_from_to
from scipy import ndimage, stats

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ATLAS_THRESHOLD = 0.10
PROX_THRESHOLDS_MM = [0.0, 2.0, 5.0, 10.0]


def lesion_rank(lesion_id):
    m = re.search(r'_L(\d+)$', str(lesion_id))
    return int(m.group(1)) if m else 1


def component_for_lesion(seg_img, rank):
    seg = np.asarray(seg_img.dataobj)
    core = np.isin(seg, [1, 3])
    lab, n = ndimage.label(core)
    if n == 0:
        raise RuntimeError('No tumor-core components')
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    order = ids[np.argsort(counts)[::-1]]
    if rank < 1 or rank > len(order):
        raise RuntimeError(f'lesion rank {rank}, available components {len(order)}')
    return lab == int(order[rank - 1])


def canonical(img):
    return nib.as_closest_canonical(img)


def same_grid(a, b, atol=1e-5):
    return a.shape == b.shape and np.allclose(a.affine, b.affine, atol=atol, rtol=0)


def distance_to_mask_mm(lesion, vessel, zooms):
    if not vessel.any():
        return np.nan
    dt = ndimage.distance_transform_edt(~vessel, sampling=np.asarray(zooms, float))
    return float(np.min(dt[lesion]))


def overlap_fraction(lesion, vessel):
    n = int(lesion.sum())
    return float((lesion & vessel).sum() / n) if n else np.nan


def exact_mcnemar(a, b):
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    atlas_neg_xuv_pos = int((~a & b).sum())
    atlas_pos_xuv_neg = int((a & ~b).sum())
    n = atlas_neg_xuv_pos + atlas_pos_xuv_neg
    if n == 0:
        return atlas_neg_xuv_pos, atlas_pos_xuv_neg, 1.0
    p = stats.binomtest(min(atlas_neg_xuv_pos, atlas_pos_xuv_neg), n=n, p=0.5).pvalue
    return atlas_neg_xuv_pos, atlas_pos_xuv_neg, float(p)


def qsummary(x):
    x = pd.to_numeric(pd.Series(x), errors='coerce').dropna().to_numpy(float)
    if len(x) == 0:
        return {'n': 0}
    return {
        'n': int(len(x)), 'mean': float(np.mean(x)),
        'sd': float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        'median': float(np.median(x)), 'q1': float(np.quantile(x, .25)),
        'q3': float(np.quantile(x, .75)), 'min': float(np.min(x)),
        'max': float(np.max(x)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project-root', required=True)
    args = ap.parse_args()

    root = Path(args.project_root).expanduser().resolve()
    work = root / 'derived/vascular_rescue/phase2d0_xuvessel_pilot'
    out = root / 'derived/vascular_rescue/phase2d1_monsalves_concordance'
    out.mkdir(parents=True, exist_ok=True)

    locked_csv = work / 'phase2d0_xuvessel_FINAL_LOCKED.csv'
    manifest_csv = work / 'phase2d0_pilot_manifest.csv'
    pred_dir = work / 'predictions_full'
    atlas_path = root / 'derived/vascular_registration/phase2c0/UBA167_registered_arterial_probability_MAX.nii.gz'

    for p in [locked_csv, manifest_csv, atlas_path]:
        if not p.exists():
            raise FileNotFoundError(p)
    if not pred_dir.exists():
        raise FileNotFoundError(pred_dir)

    locked = pd.read_csv(locked_csv)
    manifest = pd.read_csv(manifest_csv).drop_duplicates('case_id').set_index('case_id', drop=False)

    if len(locked) != 156 or locked.lesion_id.nunique() != 156 or locked.case_id.nunique() != 155:
        raise RuntimeError('Phase 2D.0 final lock is not 156 lesions / 155 cases')
    if manifest.case_id.nunique() != 155:
        raise RuntimeError('Phase 2D.0 manifest is not 155 cases')

    atlas_raw = canonical(nib.load(str(atlas_path)))
    rows, failures = [], []

    print('PCM PHASE 2D.1 — MONSALVES VASCULAR CONCORDANCE')
    print('================================================')
    print('Endpoint: minimum tumor-to-vascular distance')
    print(f'UBA167 threshold: p >= {ATLAS_THRESHOLD:.2f}')
    print('Xuvessel definition: label > 0')
    print()

    src = locked.sort_values(['case_id', 'lesion_id']).reset_index(drop=True)
    for i, r in src.iterrows():
        case_id = str(r.case_id)
        lesion_id = str(r.lesion_id)
        adjud = str(r.phase2d0_manual_adjudication)
        rank = lesion_rank(lesion_id)
        try:
            if case_id not in manifest.index:
                raise RuntimeError('case absent from manifest')
            m = manifest.loc[case_id]
            if isinstance(m, pd.DataFrame):
                m = m.iloc[0]

            sid = str(m.sample_id)
            seg_path = Path(str(m.seg_original))
            seg_img = canonical(nib.load(str(seg_path)))
            lesion = component_for_lesion(seg_img, rank)
            zooms = tuple(float(z) for z in seg_img.header.get_zooms()[:3])

            if same_grid(atlas_raw, seg_img):
                atlas_img = atlas_raw
                atlas_resampled = False
            else:
                atlas_img = resample_from_to(atlas_raw, seg_img, order=1)
                atlas_resampled = True

            atlas_prob = np.asarray(atlas_img.dataobj, dtype=np.float32)
            atlas_vessel = atlas_prob >= ATLAS_THRESHOLD
            atlas_d = distance_to_mask_mm(lesion, atlas_vessel, zooms)
            atlas_overlap = overlap_fraction(lesion, atlas_vessel)

            pred = pred_dir / f'{sid}.nii.gz'
            if not pred.exists():
                alt = pred_dir / f'{sid}_0000.nii.gz'
                pred = alt if alt.exists() else pred

            xuv_d = np.nan
            xuv_overlap = np.nan
            xuv_voxels = 0
            xuv_resampled = False
            if pred.exists():
                pred_img = canonical(nib.load(str(pred)))
                if not same_grid(pred_img, seg_img):
                    pred_img = resample_from_to(pred_img, seg_img, order=0)
                    xuv_resampled = True
                xuv = np.asarray(pred_img.dataobj) > 0
                xuv_voxels = int(xuv.sum())
                xuv_d = distance_to_mask_mm(lesion, xuv, zooms)
                xuv_overlap = overlap_fraction(lesion, xuv)

            usable = adjud in {'ACCEPT', 'ACCEPT_WITH_CAUTION'} and xuv_voxels > 0

            rec = {
                'sample_id': sid, 'case_id': case_id, 'lesion_id': lesion_id,
                'lesion_rank': rank, 'phase2d0_manual_adjudication': adjud,
                'usable_for_primary_concordance': usable,
                'atlas_threshold': ATLAS_THRESHOLD,
                'atlas_resampled_to_lesion_grid': atlas_resampled,
                'xuvessel_resampled_to_lesion_grid': xuv_resampled,
                'lesion_voxels': int(lesion.sum()),
                'atlas_vessel_voxels': int(atlas_vessel.sum()),
                'xuvessel_vessel_voxels': xuv_voxels,
                'atlas_tumor_vessel_min_mm': atlas_d,
                'xuvessel_tumor_vessel_min_mm': xuv_d,
                'distance_difference_xuvessel_minus_atlas_mm': xuv_d - atlas_d if np.isfinite(xuv_d) else np.nan,
                'absolute_distance_difference_mm': abs(xuv_d - atlas_d) if np.isfinite(xuv_d) else np.nan,
                'atlas_tumor_overlap_fraction': atlas_overlap,
                'xuvessel_tumor_overlap_fraction': xuv_overlap,
            }
            for t in PROX_THRESHOLDS_MM:
                tag = str(int(t))
                rec[f'atlas_within_{tag}mm'] = bool(np.isfinite(atlas_d) and atlas_d <= t)
                rec[f'xuvessel_within_{tag}mm'] = bool(np.isfinite(xuv_d) and xuv_d <= t)
            rows.append(rec)
        except Exception as e:
            failures.append({'case_id': case_id, 'lesion_id': lesion_id, 'error': repr(e)})

        if (i + 1) % 25 == 0 or i + 1 == len(src):
            print(f'Processed {i+1}/{len(src)} | failures={len(failures)}')

    df = pd.DataFrame(rows)
    df.to_csv(out / 'phase2d1_monsalves_lesion_level_concordance.csv', index=False)
    pd.DataFrame(failures).to_csv(out / 'phase2d1_monsalves_failures.csv', index=False)

    primary = df[df.usable_for_primary_concordance].copy()
    paired = primary[np.isfinite(primary.atlas_tumor_vessel_min_mm) & np.isfinite(primary.xuvessel_tumor_vessel_min_mm)].copy()

    xa = paired.atlas_tumor_vessel_min_mm.to_numpy(float)
    xx = paired.xuvessel_tumor_vessel_min_mm.to_numpy(float)
    diff = xx - xa
    adiff = np.abs(diff)

    if len(paired) >= 3:
        sr = stats.spearmanr(xa, xx)
        pr = stats.pearsonr(xa, xx)
        try:
            wr = stats.wilcoxon(xx, xa, zero_method='wilcox')
            wstat, wp = float(wr.statistic), float(wr.pvalue)
        except Exception:
            wstat, wp = np.nan, np.nan
    else:
        sr = type('R', (), {'statistic': np.nan, 'pvalue': np.nan})()
        pr = type('R', (), {'statistic': np.nan, 'pvalue': np.nan})()
        wstat, wp = np.nan, np.nan

    agreement = []
    for t in PROX_THRESHOLDS_MM:
        tag = str(int(t))
        a = paired[f'atlas_within_{tag}mm'].to_numpy(bool)
        x = paired[f'xuvessel_within_{tag}mm'].to_numpy(bool)
        b01, b10, mcp = exact_mcnemar(a, x)
        agreement.append({
            'threshold_mm': t, 'n': len(a),
            'atlas_positive_rate': float(np.mean(a)) if len(a) else np.nan,
            'xuvessel_positive_rate': float(np.mean(x)) if len(x) else np.nan,
            'agreement_rate': float(np.mean(a == x)) if len(a) else np.nan,
            'atlas_negative_xuvessel_positive': b01,
            'atlas_positive_xuvessel_negative': b10,
            'exact_mcnemar_p': mcp,
        })
    pd.DataFrame(agreement).to_csv(out / 'phase2d1_monsalves_proximity_agreement.csv', index=False)

    summary = {
        'locked_lesions': int(len(locked)), 'locked_cases': int(locked.case_id.nunique()),
        'usable_primary_lesions': int(len(primary)), 'paired_finite_distance_lesions': int(len(paired)),
        'atlas_threshold': ATLAS_THRESHOLD,
        'atlas_distance_summary_mm': qsummary(xa),
        'xuvessel_distance_summary_mm': qsummary(xx),
        'paired_difference_xuvessel_minus_atlas_mm': qsummary(diff),
        'absolute_distance_difference_mm': qsummary(adiff),
        'spearman_rho': float(sr.statistic), 'spearman_p': float(sr.pvalue),
        'pearson_r': float(pr.statistic), 'pearson_p': float(pr.pvalue),
        'wilcoxon_statistic': wstat, 'wilcoxon_p': wp,
        'proximity_agreement': agreement, 'failures': len(failures),
        'interpretation_boundary': {
            'UBA167': 'standardized probabilistic arterial reference; not patient-specific anatomy',
            'Xuvessel': 'case-specific MRI-derived vascular segmentation; not angiographic ground truth',
            'vessel_name_mapping': False, 'vascular_injury_risk_inference': False,
        },
    }
    (out / 'phase2d1_monsalves_summary.json').write_text(json.dumps(summary, indent=2))

    lines = [
        'PCM PHASE 2D.1 — MONSALVES VASCULAR CONCORDANCE',
        '================================================', '',
        f'Locked lesions: {len(locked)}', f'Locked cases: {locked.case_id.nunique()}',
        f'Usable Xuvessel lesions: {len(primary)}', f'Paired finite-distance lesions: {len(paired)}',
        f'UBA167 threshold: p >= {ATLAS_THRESHOLD:.2f}', '',
    ]
    if len(paired):
        lines += [
            f'Atlas distance median [IQR]: {np.median(xa):.2f} [{np.quantile(xa,.25):.2f}, {np.quantile(xa,.75):.2f}] mm',
            f'Xuvessel distance median [IQR]: {np.median(xx):.2f} [{np.quantile(xx,.25):.2f}, {np.quantile(xx,.75):.2f}] mm',
            f'Xuvessel-atlas difference median [IQR]: {np.median(diff):.2f} [{np.quantile(diff,.25):.2f}, {np.quantile(diff,.75):.2f}] mm',
            f'Absolute discrepancy median [IQR]: {np.median(adiff):.2f} [{np.quantile(adiff,.25):.2f}, {np.quantile(adiff,.75):.2f}] mm',
            f'Spearman rho: {sr.statistic:.3f} (p={sr.pvalue:.3g})',
            f'Wilcoxon paired p: {wp:.3g}', '', 'PROXIMITY AGREEMENT', '-------------------'
        ]
        for r in agreement:
            lines.append(
                f"<= {r['threshold_mm']:.0f} mm: atlas={100*r['atlas_positive_rate']:.1f}%, "
                f"Xuvessel={100*r['xuvessel_positive_rate']:.1f}%, agreement={100*r['agreement_rate']:.1f}%, "
                f"exact McNemar p={r['exact_mcnemar_p']:.3g}"
            )
    lines += ['', 'INTERPRETATION BOUNDARY', '-----------------------',
              'UBA167 is a standardized normal-reference arterial probability layer.',
              'Xuvessel is case-specific MRI-derived vasculature from tumor-bearing T1c.',
              'Neither is interpreted as angiographic vessel-specific ground truth.',
              'No vessel-name mapping and no patient-specific vascular-risk inference.', '',
              f'Computation failures: {len(failures)}']
    (out / 'phase2d1_monsalves_summary.txt').write_text('\n'.join(lines) + '\n')

    pdf = out / 'PCM_PHASE2D1_MONSALVES_VASCULAR_CONCORDANCE_QC.pdf'
    with PdfPages(pdf) as pp:
        fig = plt.figure(figsize=(8.5,11))
        fig.text(.08,.94,'PCM Phase 2D.1 — Monsalves vascular concordance',fontsize=16,weight='bold')
        fig.text(.08,.89,'Normal arterial atlas vs case-specific MRI-derived vasculature',fontsize=11)
        fig.text(.08,.80,
                 f'Locked cohort: 156 lesions / 155 cases\nPrimary concordance set: {len(primary)} lesions\n'
                 f'UBA167 threshold: p ≥ {ATLAS_THRESHOLD:.2f}\nSpearman ρ: {sr.statistic:.3f} (p={sr.pvalue:.3g})\n'
                 + (f'Median |distance discrepancy|: {np.median(adiff):.2f} mm' if len(adiff) else 'No paired distances'),
                 fontsize=11,linespacing=1.5)
        fig.text(.08,.57,'Interpretation boundary',fontsize=12,weight='bold')
        fig.text(.08,.51,
                 'UBA167 = standardized probabilistic reference anatomy.\n'
                 'Xuvessel = case-specific MRI-derived vascular segmentation.\n'
                 'No vessel-name mapping; no angiographic-ground-truth claim; no injury-risk inference.',
                 fontsize=10.5,linespacing=1.5)
        fig.text(.08,.31,'Question addressed',fontsize=12,weight='bold')
        fig.text(.08,.25,
                 'Does vascular proximity measured from normal atlas anatomy agree with\n'
                 'vascular proximity estimated directly from the tumor-bearing MRI?',fontsize=11,linespacing=1.5)
        plt.axis('off'); pp.savefig(fig,bbox_inches='tight'); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8,7))
        ax.scatter(xa,xx,s=24,alpha=.65)
        if len(paired):
            lim=max(float(np.max(xa)),float(np.max(xx)),1.0)
            ax.plot([0,lim],[0,lim],'--',lw=1)
            ax.set_xlim(0,lim*1.03); ax.set_ylim(0,lim*1.03)
        ax.set_xlabel('UBA167 atlas tumor-to-arterial distance (mm)')
        ax.set_ylabel('Xuvessel tumor-to-vascular distance (mm)')
        ax.set_title('Paired lesion-level vascular proximity')
        ax.text(.03,.97,f'n={len(paired)}\nSpearman ρ={sr.statistic:.3f}',transform=ax.transAxes,va='top')
        fig.tight_layout(); pp.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8,6))
        ax.hist(diff,bins=24); ax.axvline(0,ls='--',lw=1)
        if len(diff): ax.axvline(np.median(diff),lw=1.2)
        ax.set_xlabel('Xuvessel − UBA167 minimum distance (mm)')
        ax.set_ylabel('Lesions'); ax.set_title('Paired difference in tumor-to-vascular distance')
        fig.tight_layout(); pp.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8,6))
        ts=[r['threshold_mm'] for r in agreement]
        ar=[100*r['atlas_positive_rate'] for r in agreement]
        xr=[100*r['xuvessel_positive_rate'] for r in agreement]
        ax.plot(ts,ar,marker='o',label='UBA167 atlas')
        ax.plot(ts,xr,marker='s',label='Xuvessel')
        ax.set_xlabel('Proximity threshold (mm)'); ax.set_ylabel('Lesions meeting threshold (%)')
        ax.set_title('Vascular-proximity classification sensitivity'); ax.set_xticks(ts); ax.legend(frameon=False)
        fig.tight_layout(); pp.savefig(fig); plt.close(fig)

    print('\nPHASE 2D.1 COMPLETE')
    print('====================')
    print('Rows:',len(df))
    print('Primary concordance lesions:',len(primary))
    print('Paired finite-distance lesions:',len(paired))
    print(f'Spearman rho: {sr.statistic:.4f} | p={sr.pvalue:.6g}')
    if len(diff):
        print(f'Median Xuvessel-atlas difference: {np.median(diff):.3f} mm')
        print(f'Median absolute discrepancy: {np.median(adiff):.3f} mm')
    print('\nOutputs:')
    for name in [
        'phase2d1_monsalves_lesion_level_concordance.csv',
        'phase2d1_monsalves_proximity_agreement.csv',
        'phase2d1_monsalves_summary.txt',
        'phase2d1_monsalves_summary.json',
        'PCM_PHASE2D1_MONSALVES_VASCULAR_CONCORDANCE_QC.pdf']:
        print(out / name)
    print('\nNo vessel-name mapping. No angiographic-ground-truth claim. No vascular-risk inference.')


if __name__ == '__main__':
    main()
