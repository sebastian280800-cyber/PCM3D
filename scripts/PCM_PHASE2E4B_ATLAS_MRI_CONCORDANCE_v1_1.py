#!/usr/bin/env python3
"""Pilot atlas–MRI descriptive concordance. Read-only inputs, exact canonical grids.
No mask corrections, registration optimization, or interpolation. Distances are
voxel-center distances, not continuous surface distances or clinical clearance.
"""
import argparse, csv, hashlib, json, re, shutil, tempfile, zipfile
from pathlib import Path
from collections import Counter
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

BASE=Path('derived/brainstem_model/phase2e1_tumorsynth')
LOCK=BASE/'phase2e3c_qc_lock_v1_0'
MAN=BASE/'pilot_12_selection_v1_0/pilot_12_manifest.csv'
BS='derived/objective_cohort/phase1c/SRI24_LPBA40_BRAINSTEM_label182.nii.gz'
LP='atlases/sri24_labels/lpba40_DISCRETE_SANITIZED.nii.gz'
EL='derived/objective_cohort/phase1c/phase1c_CORRIDOR_MODEL_ELIGIBLE.csv'
CO='derived/vascular_rescue/phase2d0_xuvessel_pilot/phase2d0_xuvessel_FINAL_LOCKED.csv'
LABEL='atlases/sri24_labels/sri24/LPBA40-labels.txt'
REG='derived/registration_audit/phase1b4/phase1b4_registration_summary.txt'
HIST_MASKS={
    'pontine':'derived/objective_cohort/phase1c/SRI24_PONTINE_SURROGATE_from_LPBA40_brainstem.nii.gz',
    'strict':'derived/objective_cohort/phase1c/PCM_STRICT_UPPER_VENTRAL_BRAINSTEM_ROI.nii.gz',
    'extended':'derived/objective_cohort/phase1c/PCM_EXTENDED_UPPER_VENTRAL_BRAINSTEM_ROI.nii.gz',
}
REPORT_SHA='c833acbfa077e25d579a794b65d581de2d0538a095d2ae286a2deb3d714caa6a'

def check(x,msg):
    if not x: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def verified(p, digest):
    check(sha(p)==digest,f'Hash mismatch: {p}'); return p
def readrows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(p,rows):
    check(bool(rows),f'Empty output: {p}')
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def canonical(p,ref=None):
    import nibabel as nib
    im=nib.as_closest_canonical(nib.load(str(p)))
    check(len(im.shape)==3 and nib.aff2axcodes(im.affine)==('R','A','S'),f'Not 3D RAS: {p}')
    check(np.allclose(im.affine[:3,:3],np.eye(3),atol=1e-4,rtol=0),f'Not orthogonal 1-mm grid: {p}')
    check(im.header.get_xyzt_units()[0] in ('mm','unknown'),f'Unexpected units: {p}')
    if ref is not None:check(im.shape==ref.shape and np.allclose(im.affine,ref.affine,atol=1e-4,rtol=0),f'Grid mismatch: {p}')
    a=np.asarray(im.dataobj);check(np.isfinite(a).all(),f'Nonfinite: {p}')
    return im,a

def binary(a):
    check(np.isin(a,[0,1]).all() and np.any(a),'Invalid binary mask');return a.astype(bool)
def components(seg):
    cc,n=ndimage.label(np.isin(seg,[1,3]),structure=ndimage.generate_binary_structure(3,2))
    counts=np.bincount(cc.ravel()); comps=[(i,int(counts[i])) for i in range(1,n+1) if counts[i]>=50]
    comps.sort(key=lambda x:x[1],reverse=True);return cc,comps

def reconstruct(cc,comps,row):
    rank=int(row['component_rank_by_core_volume']);check(1<=rank<=len(comps),'Rank unavailable: '+row['lesion_id'])
    k,n=comps[rank-1];mask=cc==k
    xyz=np.argwhere(mask).mean(axis=0);expected=np.array([float(row['centroid_vox_'+a]) for a in 'RAS'])
    check(n==int(row['component_voxels_reconstructed']),f"Historical count mismatch: {row['lesion_id']} {n}")
    check(np.allclose(xyz,expected,atol=1e-5,rtol=0),f"Historical centroid mismatch: {row['lesion_id']} {xyz} vs {expected}")
    return mask,xyz

def surface(a):return a & ~ndimage.binary_erosion(a,structure=ndimage.generate_binary_structure(3,1),border_value=0)
def pts(a,aff):
    xyz=np.argwhere(a);return xyz@aff[:3,:3].T+aff[:3,3]
def concord(a,b,aff):
    na=int(a.sum());nb=int(b.sum());over=int((a&b).sum());check(na>0 and nb>0,'Empty structure')
    ac=pts(a,aff).mean(axis=0);bc=pts(b,aff).mean(axis=0);delta=bc-ac
    x=pts(surface(a),aff);y=pts(surface(b),aff)
    d1=cKDTree(y).query(x)[0];d2=cKDTree(x).query(y)[0]
    return dict(atlas_volume_cm3=na/1000,mri_volume_cm3=nb/1000,volume_difference_cm3=(nb-na)/1000,volume_difference_pct=100*(nb-na)/na,overlap_mm3=over,dice=2*over/(na+nb),jaccard=over/(na+nb-over),assd_mm=float((d1.mean()+d2.mean())/2),hd95_mm=float(max(np.percentile(d1,95),np.percentile(d2,95))),**{f'atlas_centroid_{k}_mm':float(v) for k,v in zip('RAS',ac)},**{f'mri_centroid_{k}_mm':float(v) for k,v in zip('RAS',bc)},**{f'offset_{k}_mm':float(v) for k,v in zip('RAS',delta)},centroid_offset_mm=float(np.linalg.norm(delta)))
def proximity(les,struct,aff):
    overlap=int((les&struct).sum())
    # If disjoint, the minimum center-to-center pair lies on both boundaries.
    d=0.0 if overlap else float(cKDTree(pts(surface(struct),aff)).query(pts(surface(les),aff))[0].min())
    return d,overlap

def summarize(rows,keys,fields):
    out=[]
    for structure in ('brainstem','cerebellum'):
        for subset,col in [('strict','strict_include'),('expanded','expanded_include')]:
            ss=[r for r in rows if r['structure']==structure and r[col]==1]
            for field in fields:
                vals=np.array([float(r[field]) for r in ss]);check(len(vals)>0,'Empty analytic set')
                out.append(dict(structure=structure,subset=subset,n_cases=len({r['case_id'] for r in ss}),n_rows=len(ss),metric=field,median=float(np.median(vals)),q1=float(np.percentile(vals,25)),q3=float(np.percentile(vals,75)),minimum=float(vals.min()),maximum=float(vals.max())))
    return out

def registration_evidence(root, explicit=None, allow_pilot_only=False):
    """Recover the original gate if available. Never invent a historical decision."""
    p=root/REG
    if explicit is not None:
        p=explicit.expanduser().resolve()
        check(p.is_file(),f'Explicit historical report does not exist: {p}')
    elif not p.is_file():
        matches=sorted(x for x in root.parent.rglob(Path(REG).name) if x.is_file())
        if matches:
            check(len({sha(x) for x in matches})==1,
                  'Different historical reports found; specify --registration-summary: '+str(matches))
            p=matches[0]
    if p.is_file():
        reg=p.read_text(encoding='utf-8')
        gate=re.search(r'DECISION GATE:\s*(\w+)',reg)
        check(gate is not None and gate.group(1) in ('AFFINE_MAPPING_PREFERRED','AFFINE_AND_INDEX_SIMILAR','INDEX_GRID_PREFERRED'),
              'Historical registration gate absent/unresolved: '+str(p))
        check('Unique canonical shapes: 1' in reg and 'Unique canonical affine hashes: 1' in reg,'Historical grid gate failed')
        return reg,dict(status='HISTORICAL_REPORT_RECOVERED',decision=gate.group(1),source=str(p),sha256=sha(p))
    check(allow_pilot_only,'Historical report not found in project. Recover it or explicitly use --allow-pilot-grid-only for the descriptive pilot.')
    return ('HISTORICAL PHASE 1B.4 REPORT NOT AVAILABLE.\n'
            'No historical decision asserted. Pilot-only comparison in the preserved Phase 1C grid.\n'
            'Requires exact canonical grids, historical atlas identity and independent reproduction of Phase 1C lesion and ROI metrics.\n'
            'This does not establish anatomical registration or validate the full cohort.\n'),dict(status='HISTORICAL_REPORT_UNAVAILABLE_PILOT_ONLY',decision=None,source=None,sha256=None)

def historical_geometry(mask,xyz,row,hist,dist):
    n=int(mask.sum());lid=row['lesion_id'];center=np.argwhere(hist['pontine']).mean(axis=0)
    cidx=tuple(np.clip(np.round(xyz).astype(int),0,np.array(mask.shape)-1))
    values={
        'strict_roi_overlap_voxels':int((mask&hist['strict']).sum()),
        'extended_roi_overlap_voxels':int((mask&hist['extended']).sum()),
        'pontine_anchor_overlap_fraction':int((mask&hist['pontine']).sum())/n,
        'min_distance_to_pontine_anchor_mm':float(dist[mask].min()),
        'mean_distance_to_pontine_anchor_mm':float(dist[mask].mean()),
        **{'centroid_relative_to_pontine_anchor_'+k+'_mm':float(v) for k,v in zip('RAS',xyz-center)},
    }
    for k,v in values.items():
        check(np.isclose(v,float(row[k]),atol=1e-5,rtol=0),f'Historical ROI metric mismatch: {lid} {k}: {v} vs {row[k]}')
    for k in ('strict','extended'):
        key='centroid_inside_'+k+'_roi'
        check(str(bool(hist[k][cidx])).lower()==str(row[key]).lower(),f'Historical ROI membership mismatch: {lid} {key}')
    return values

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,required=True);ap.add_argument('--evidence',type=Path,required=True);ap.add_argument('--package',type=Path,required=True);ap.add_argument('--registration-summary',type=Path);ap.add_argument('--allow-pilot-grid-only',action='store_true',help='Allow descriptive pilot only if the historical report cannot be recovered');args=ap.parse_args()
    root=args.root.expanduser().resolve();package=args.package.expanduser().resolve();out=root/BASE/'phase2e4b_atlas_mri_v1_1'
    check(not out.exists() and not package.exists(),'Output already exists; preserve prior run and use a new path/version if needed')
    with zipfile.ZipFile(args.evidence) as z:
        check(z.testzip() is None,'Evidence CRC failure');raw=z.read('spatial_reference_report.json');check(hashlib.sha256(raw).hexdigest()==REPORT_SHA,'Evidence report changed');rep=json.loads(raw)
    lock=json.loads(verified(root/LOCK/'QC_LOCK.json',rep['lock_sha256']).read_text());check(lock['status']=='LOCKED','QC not locked')
    for rel,key in [(LOCK/'QC_FINAL_LOCKED.csv','final_qc_sha256'),(LOCK/'analysis_sets.csv','analysis_sets_sha256'),(MAN,'manifest_sha256'),(CO,'locked_cohort_sha256')]:verified(root/rel,lock[key])
    verified(root/LABEL,rep['labels_sha256'])
    for rel in (BS,LP):verified(root/rel,rep['atlases'][rel]['sha256'])
    for rel,meta in rep['tables'].items():verified(root/rel,meta['source_sha256'])
    for rel,meta in rep['scripts'].items():verified(root.parent/rel,meta['sha256'])
    reg,regmeta=registration_evidence(root,args.registration_summary,args.allow_pilot_grid_only)
    print('Historical registration evidence:',regmeta['status'],regmeta['decision'],flush=True)
    man=readrows(root/MAN);cases={r['case_id']:r for r in man};check(len(man)==len(cases)==12,'Wrong pilot count')
    qc=readrows(root/LOCK/'QC_FINAL_LOCKED.csv');qmap={(r['case_id'],r['structure']):r for r in qc};check(len(qc)==len(qmap)==36,'Wrong QC count')
    for r in qc:
        verified(root/r['mask_path'],r['mask_sha256'])
        check((r['strict_include'],r['expanded_include'])=={'ACCEPT':('1','1'),'ACCEPT_WITH_CAUTION':('0','1'),'REJECT':('0','0')}[r['final_qc']],'QC inclusion mismatch')
    for s in ('brainstem','cerebellum','fourth_ventricle'):
        rr=[r for r in qc if r['structure']==s];check(len(rr)==12 and sum(int(r['strict_include']) for r in rr)==lock['counts'][s]['strict_n'] and sum(int(r['expanded_include']) for r in rr)==lock['counts'][s]['expanded_n'],'Denominator mismatch')
    ref,aa=canonical(root/BS);atlasbs=binary(aa);_,labels=canonical(root/LP,ref);check(np.array_equal(atlasbs,labels==182) and atlasbs.sum()==30434,'Atlas BS identity failed');atlases={'brainstem':atlasbs,'cerebellum':labels==181};check(atlases['cerebellum'].sum()==133199,'Atlas CB count mismatch')
    hist={k:binary(canonical(root/p,ref)[1]) for k,p in HIST_MASKS.items()}
    check(not np.any(hist['pontine'] & ~atlasbs),'Historical pontine surrogate not contained in brainstem')
    dist=ndimage.distance_transform_edt(~hist['pontine'],sampling=(1.,1.,1.))
    hist_hashes={p:sha(root/p) for p in HIST_MASKS.values()}
    elig=[r for r in readrows(root/EL) if r['case_id'] in cases];co=[r for r in readrows(root/CO) if r['case_id'] in cases]
    check(len(elig)==len(co)==13 and len({r['lesion_id'] for r in elig})==13 and {r['lesion_id'] for r in elig}=={r['lesion_id'] for r in co},'Eligible lesion sets differ')
    check({r['lesion_id'] for r in man}<={r['lesion_id'] for r in elig},'Representative lesions missing')
    print('=== LOCK / REFERENCE GRID / ATLAS IDENTITY: PASS ===',flush=True)
    out.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.e4b_',dir=out.parent));package.parent.mkdir(parents=True,exist_ok=True)
    tempzip=None
    try:
        anatomy=[];lesions=[];prox=[];fv=[]
        import nibabel as nib
        (stage/'lesion_masks').mkdir()
        for c,m in cases.items():
            d=root/'data/brats/raw/extracted/training/BraTS-MEN-Train'/c
            mp=verified(d/(c+'-t1c.nii.gz'),m['t1c_sha256']);rp=verified(d/(c+'-seg.nii.gz'),m['brats_seg_sha256']);canonical(mp,ref);_,seg=canonical(rp,ref)
            check(np.isin(seg,[0,1,2,3]).all(),f'Unexpected BraTS label: {c}');cc,comps=components(seg);del seg
            structures={}
            for s in ('brainstem','cerebellum','fourth_ventricle'):
                q=qmap[c,s];_,a=canonical(root/q['mask_path'],ref);b=binary(a);check(int(b.sum())==int(q['voxels']),f'Locked voxel mismatch: {c}/{s}');structures[s]=b
                common=dict(case_id=c,stratum=m['stratum'],structure=s,final_qc=q['final_qc'],strict_include=int(q['strict_include']),expanded_include=int(q['expanded_include']),interface_flag=q['interface_flag'])
                if s in atlases:
                    # Rejected masks retained in audit table but not analytic summaries.
                    anatomy.append(dict(**common,**concord(atlases[s],b,ref.affine)))
                else:fv.append(dict(**common,mri_volume_cm3=int(b.sum())/1000,atlas_comparison='NOT_AVAILABLE_IN_LPBA40'))
            for r in [r for r in elig if r['case_id']==c]:
                mask,xyz=reconstruct(cc,comps,r);n=int(mask.sum());lid=r['lesion_id'];representative=int(lid==m['lesion_id']);world=nib.affines.apply_affine(ref.affine,xyz)
                expect=np.array([float(r['centroid_world_'+k+'_mm']) for k in 'RAS']);check(np.allclose(world,expect,atol=1e-5,rtol=0),'World centroid mismatch: '+lid)
                historical=historical_geometry(mask,xyz,r,hist,dist)
                p=stage/'lesion_masks'/(lid+'.nii.gz');im=nib.Nifti1Image(mask.astype(np.uint8),ref.affine);im.header.set_xyzt_units('mm');nib.save(im,p)
                base=dict(case_id=c,lesion_id=lid,stratum=m['stratum'],representative=representative,rank=int(r['component_rank_by_core_volume']),historical_core_volume_cm3=float(r['core_volume_cm3']),phase1c_reconstructed_voxels=n,reconstructed_volume_cm3=n/1000)
                lesions.append(dict(**base,centroid_R_mm=float(world[0]),centroid_A_mm=float(world[1]),centroid_S_mm=float(world[2]),mask_sha256=sha(p),historical_roi_reproduction='PASS',**historical))
                for s,a in atlases.items():
                    q=qmap[c,s];ad,ao=proximity(mask,a,ref.affine);md,mo=proximity(mask,structures[s],ref.affine)
                    prox.append(dict(**base,structure=s,final_qc=q['final_qc'],strict_include=int(q['strict_include']),expanded_include=int(q['expanded_include']),interface_flag=q['interface_flag'],atlas_min_center_distance_mm=ad,mri_min_center_distance_mm=md,distance_difference_mm=md-ad,absolute_distance_difference_mm=abs(md-ad),atlas_overlap_mm3=ao,mri_overlap_mm3=mo))
            print('PASS',c,'lesions:',sum(r['case_id']==c for r in elig),flush=True)
        check(len(anatomy)==24 and len(fv)==12 and len(lesions)==13 and len(prox)==26,'Output count mismatch')
        primary=[r for r in prox if r['representative']==1];check(len(primary)==24,'Representative lesion count mismatch')
        af=['dice','jaccard','assd_mm','hd95_mm','centroid_offset_mm','volume_difference_cm3','volume_difference_pct','mri_volume_cm3']
        pf=['atlas_min_center_distance_mm','mri_min_center_distance_mm','distance_difference_mm','absolute_distance_difference_mm','atlas_overlap_mm3','mri_overlap_mm3']
        writecsv(stage/'anatomical_concordance_all_qc.csv',anatomy);writecsv(stage/'fourth_ventricle_mri_only.csv',fv);writecsv(stage/'lesion_reconstruction.csv',lesions);writecsv(stage/'proximity_representative_12.csv',primary);writecsv(stage/'proximity_all_13_descriptive.csv',prox)
        writecsv(stage/'anatomical_summary.csv',summarize(anatomy,[],af));writecsv(stage/'proximity_summary_representative.csv',summarize(primary,[],pf));writecsv(stage/'proximity_summary_all_13_descriptive.csv',summarize(prox,[],pf))
        (stage/'historical_registration_summary.txt').write_text(reg)
        dump(stage/'audit_summary.json',dict(status='COMPUTATIONAL_CONCORDANCE_COMPLETE',n_cases=12,n_eligible_lesions=13,n_representative_lesions=12,counts=lock['counts'],lock_sha256=rep['lock_sha256'],evidence_report_sha256=REPORT_SHA,atlas_hashes={k:rep['atlases'][k]['sha256'] for k in (BS,LP)},historical_registration_gate=regmeta['decision'],registration_summary_sha256=regmeta['sha256'],registration_evidence=regmeta,historical_roi_mask_hashes=hist_hashes,historical_roi_reproduction='13/13 PASS',method='canonical RAS reorientation only; same affine; historical Phase1C component rank, count, centroid, pontine proximity and ROI overlap reproduced',distance_definition='minimum voxel-center distance; overlap gives zero; ASSD mean of directed surface means; HD95 max of directed p95; 6-connected boundary; no surface interpolation',units='1-mm grid per historical protocol; unknown NIfTI unit fields retained in sources',limitations='Descriptive purposive pilot; not independent anatomical ground truth; offsets not tumor-induced displacement; rejected masks excluded from summaries; caution only in expanded summaries; fourth ventricle has no LPBA40 comparator; all-13 analysis includes repeated patient and is descriptive only. Atlas and MRI label definitions may differ. If the Phase 1B.4 report is unavailable, this is explicitly a pilot-only comparison and no historical registration decision or full-cohort registration is asserted.'))
        for p in sorted(stage.glob('*.csv')):print(p.name,flush=True)
        fd,name=tempfile.mkstemp(prefix='.e4b_',suffix='.zip',dir=package.parent);import os;os.close(fd);tempzip=Path(name)
        with zipfile.ZipFile(tempzip,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(stage.iterdir()):
                if p.is_file():z.write(p,p.name)
        with zipfile.ZipFile(tempzip) as z:check(z.testzip() is None,'Output CRC failure')
        stage.rename(out);tempzip.rename(package)
    finally:
        if stage.exists():shutil.rmtree(stage)
        if tempzip is not None and tempzip.exists():tempzip.unlink()
    print('=== PHASE 2E.4B ATLAS-MRI CONCORDANCE COMPLETE ===')
    print('12 cases / 13 reconstructed lesions / 24 anatomical comparisons')
    print('Historical Phase 1C ROI reproduction: 13/13 PASS')
    print('ZIP:',package,'SHA256:',sha(package));print('Output:',out)
if __name__=='__main__':main()
