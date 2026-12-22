#!/usr/bin/env python3
"""Phase 2E.4a: export minimal spatial/lesion provenance for review.
Read-only for project inputs; no resampling, registration, or segmentation.
"""
import argparse, csv, hashlib, json, os, tempfile, zipfile
from pathlib import Path
from collections import Counter

BASE = Path('derived/brainstem_model/phase2e1_tumorsynth')
LOCK = BASE/'phase2e3c_qc_lock_v1_0'
MAN = BASE/'pilot_12_selection_v1_0/pilot_12_manifest.csv'
COHORT = Path('derived/vascular_rescue/phase2d0_xuvessel_pilot/phase2d0_xuvessel_FINAL_LOCKED.csv')
BS = 'derived/objective_cohort/phase1c/SRI24_LPBA40_BRAINSTEM_label182.nii.gz'
ATLASES = [BS, 'atlases/sri24_labels/lpba40_DISCRETE_SANITIZED.nii.gz', 'atlases/sri24_labels/sri24/lpba40.nii', 'atlases/sri24_labels/lpba40_neuroconductor.nii.gz', 'atlases/sri24_stripped/sri24/spgr.nii']
LABELS = 'atlases/sri24_labels/sri24/LPBA40-labels.txt'
SCRIPTS = ['Scrips/PCM_PHASE1A_PRESCREEN_v1_1_LOW_MEMORY.py', 'Scrips/PHASE 1/PCM_PHASE1B4_REGISTRATION_AUDIT_v1_0.py', 'Scrips/PHASE 1/PCM_PHASE1C_OBJECTIVE_COHORT_v1_5.py', 'Scrips/PHASE 2/PCM_PHASE2A_CORRIDOR_MODEL_v1_0.py']
TABLES = ['derived/geometry/brats_lesion_geometry.csv', 'derived/objective_cohort/phase1c/phase1c_CORRIDOR_MODEL_ELIGIBLE.csv', 'derived/objective_cohort/phase1c/phase1c_all_lesion_objective_features.csv', str(COHORT)]

def check(cond, msg):
    if not cond: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def rows(p):
    with Path(p).open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def filter_table(p, cases):
    import io
    src=rows(p); check(bool(src),f'Empty source: {p}')
    hits=Counter(); selected=[]
    for r in src:
        # IDs may appear as lesion_id, case_id, or within a source path.
        vals='\t'.join(str(v or '') for v in r.values())
        match=[c for c in cases if c in vals]
        if match:
            selected.append(r); hits.update(match)
    check(set(hits)==set(cases),f'{p}: missing cases {sorted(set(cases)-set(hits))}')
    buf=io.StringIO(newline=''); w=csv.DictWriter(buf,fieldnames=list(src[0])); w.writeheader(); w.writerows(selected)
    return buf.getvalue(), {'total_rows':len(src),'exported_rows':len(selected),'rows_by_case':dict(hits),'source_sha256':sha(p),'columns':list(src[0])}

def grid(im):
    import numpy as np, nibabel as nib
    q,qc=im.get_qform(coded=True); s,sc=im.get_sform(coded=True)
    return {'shape':list(im.shape),'affine':im.affine.tolist(),'orientation':list(nib.aff2axcodes(im.affine)), 'zooms':[float(v) for v in im.header.get_zooms()],'spatial_units':list(im.header.get_xyzt_units()), 'qform_code':int(qc),'qform':q.tolist() if q is not None else None,'sform_code':int(sc),'sform':s.tolist() if s is not None else None,'voxel_mm3_if_units_mm':float(abs(np.linalg.det(im.affine[:3,:3])))}

def json_numpy_default(value):
    import numpy as np
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')

def same_grid(a,b):
    import numpy as np
    return a.shape==b.shape and np.allclose(a.affine,b.affine,rtol=0,atol=1e-4)

def main():
    import numpy as np, nibabel as nib
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',required=True,type=Path); ap.add_argument('--zip',required=True,type=Path); a=ap.parse_args()
    root=a.root.resolve(); dest=a.zip.expanduser().resolve(); check(not dest.exists(),f'Output already exists: {dest}')
    lock=json.loads((root/LOCK/'QC_LOCK.json').read_text()); check(lock['status']=='LOCKED','QC not locked')
    for p,key in [(LOCK/'analysis_sets.csv','analysis_sets_sha256'),(LOCK/'QC_FINAL_LOCKED.csv','final_qc_sha256'),(LOCK/'atlas_lesion_input_inventory.csv','inventory_sha256'),(MAN,'manifest_sha256'),(COHORT,'locked_cohort_sha256')]:
        check(sha(root/p)==lock[key],f'Locked input changed: {p}')
    man=rows(root/MAN); cases=[r['case_id'] for r in man]; check(len(cases)==12 and len(set(cases))==12,'Wrong pilot count')
    qc=rows(root/LOCK/'QC_FINAL_LOCKED.csv'); sets=rows(root/LOCK/'analysis_sets.csv')
    check(len(qc)==len(sets)==36 and {(r['case_id'],r['structure']) for r in qc}=={(c,s) for c in cases for s in ('brainstem','cerebellum','fourth_ventricle')},'QC structure mismatch')
    bycase={r['case_id']:r for r in man}
    for r in qc:
        check(r['lesion_id']==bycase[r['case_id']]['lesion_id'],'Lesion ID mismatch')
        check(sha(root/r['mask_path'])==r['mask_sha256'],'Locked mask changed: '+r['mask_path'])
    print('=== LOCK AND 36 MASK HASHES: PASS ===',flush=True)
    inv={r['path']:r for r in rows(root/LOCK/'atlas_lesion_input_inventory.csv')}
    report={'status':'EVIDENCE_EXPORTED_NOT_REGISTRATION_VALIDATED','lock_sha256':sha(root/LOCK/'QC_LOCK.json'),'atlases':{},'patients':{},'tables':{},'scripts':{},'labels_sha256':sha(root/LABELS),'notes':['Same grid or orientation-only equivalence does not establish anatomical registration.','No atlas labels except historical brainstem 182 are assigned by this script.','No lesion reconstruction or resampling performed.']}
    def source(rel, script=False):
        p=(root.parent if script else root)/rel
        check(rel in inv and p.is_file(),f'Missing inventory source: {rel}')
        check(p.stat().st_size==int(inv[rel]['bytes']),f'Inventory size changed: {rel}')
        return p
    bs=nib.load(source(BS)); b=np.asarray(bs.dataobj); check(np.isin(b,[0,1]).all() and np.any(b),'Historical brainstem not a nonempty binary mask')
    bcan=nib.as_closest_canonical(bs); bc=np.asarray(bcan.dataobj)>0
    for rel in ATLASES:
        p=source(rel); im=nib.load(p); item={**grid(im),'sha256':sha(p),'bytes':p.stat().st_size,'exact_grid_vs_brainstem':bool(same_grid(im,bs))}
        can=nib.as_closest_canonical(im); item['orientation_only_grid_vs_brainstem']=bool(same_grid(can,bcan))
        if rel!=ATLASES[-1]:
            arr=np.asarray(im.dataobj); check(np.isfinite(arr).all(),f'Nonfinite atlas values: {rel}')
            vals,counts=np.unique(arr,return_counts=True); item['integer_labels']=bool(np.equal(vals,np.rint(vals)).all()); item['unique_value_count']=int(len(vals))
            if item['integer_labels'] and len(vals)<=1024: item['label_voxel_counts']={str(int(v)):int(n) for v,n in zip(vals,counts)}
            if rel!=BS and item['integer_labels'] and item['orientation_only_grid_vs_brainstem']:
                am=np.asarray(can.dataobj)==182; overlap=int(np.count_nonzero(am&bc)); total=int(am.sum()+bc.sum())
                item['label182_vs_historical_brainstem']={'identical':bool(np.array_equal(am,bc)), 'dice':2*overlap/total,'label182_voxels':int(am.sum()),'historical_voxels':int(bc.sum())}
            del arr
        report['atlases'][rel]=item; print('ATLAS HEADER:',rel,flush=True)
    for r in man:
        c=r['case_id']; d=root/'data/brats/raw/extracted/training/BraTS-MEN-Train'/c; mp=d/(c+'-t1c.nii.gz'); rp=d/(c+'-seg.nii.gz')
        check(sha(mp)==r['t1c_sha256'] and sha(rp)==r['brats_seg_sha256'],f'{c}: original hash mismatch')
        m=nib.load(mp); seg=nib.load(rp); check(same_grid(m,seg),f'{c}: MRI/seg grid mismatch')
        v,n=np.unique(np.asarray(seg.dataobj),return_counts=True)
        report['patients'][c]={'lesion_id':r['lesion_id'],'locked_volume_cm3':float(r['lesion_volume_cm3']),'mri_sha256':r['t1c_sha256'],'seg_sha256':r['brats_seg_sha256'],'mri':grid(m),'seg':grid(seg),'whole_seg_label_counts':{str(float(x)):int(y) for x,y in zip(v,n)},'exact_grid_vs_historical_brainstem':bool(same_grid(m,bs)), 'orientation_only_grid_vs_historical_brainstem':bool(same_grid(nib.as_closest_canonical(m),bcan))}
        print('SOURCE GRID:',c,'exact=',report['patients'][c]['exact_grid_vs_historical_brainstem'],'orientation-only=',report['patients'][c]['orientation_only_grid_vs_historical_brainstem'],flush=True)
    dest.parent.mkdir(parents=True,exist_ok=True); fd,tmp=tempfile.mkstemp(prefix='.phase2e4a_',suffix='.zip',dir=dest.parent); os.close(fd)
    try:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for rel in SCRIPTS:
                p=source(rel,True); report['scripts'][rel]={'sha256':sha(p),'bytes':p.stat().st_size}; z.write(p,'prior_scripts/'+p.name)
            z.write(source(LABELS),'atlas/LPBA40-labels.txt')
            for rel in TABLES:
                p=source(rel); txt,meta=filter_table(p,cases); report['tables'][rel]=meta; z.writestr('pilot_rows/'+p.name,txt); print('TABLE:',p.name,meta['exported_rows'],'rows',flush=True)
            for rel in [LOCK/'QC_LOCK.json',LOCK/'analysis_sets.csv',LOCK/'QC_FINAL_LOCKED.csv',MAN]: z.write(root/rel,'locked/'+rel.name)
            z.writestr('spatial_reference_report.json',json.dumps(report,indent=2,allow_nan=False,default=json_numpy_default)+'\n')
        with zipfile.ZipFile(tmp) as z: check(z.testzip() is None,'ZIP CRC failure')
        os.replace(tmp,dest)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    print('=== PHASE 2E.4A EVIDENCE PACKAGE COMPLETE ===')
    print('Registration and lesion reconstruction: PENDING REVIEW')
    print('ZIP:',dest,'SHA256:',sha(dest),'bytes:',dest.stat().st_size)

if __name__=='__main__': main()
