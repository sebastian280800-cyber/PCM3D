#!/usr/bin/env python3
"""Verify immutable CPU/GPU bridge, reproduce locked lesion proximity, stage T1c only.
No inference, no upload, no original files modified. Run in pcm_brainstem.
"""
raise RuntimeError("Private pilot identifiers were replaced. Restore the verified original outside Git before execution.")
import argparse,csv,hashlib,io,json,zipfile,tempfile,os
from pathlib import Path
from datetime import datetime,timezone
BASE=Path('derived/brainstem_model/phase2e1_tumorsynth')
LOCK=BASE/'phase2e3c_qc_lock_v1_0'
PILOT=BASE/'phase2e4b_atlas_mri_v1_1'
MAN=BASE/'phase2e5a_expansion_manifest_v1_0'
BRIDGE_SHA='ee1a67c8672e5bb1dc9f75dd607af9461443fea0be0b397c02ca990438471efa'
EXP_SHA='fa64ec8a194434373d68e0bee77a1672490b5c351adc16b660039b5dde6ba927'
PILOT_SHA='344e22ce5cf7922f14eca6f4321539d429b2594d9c30a0f1abf6b31b0cf8b0e5'
QC_SHA='be539d073d753428a1ebf218fbc2d7c052faee70c0c6e2a6ab0a4640e7de214b'
IDS=['BraTS-MEN-'+s+'-000' for s in ['LOCAL_02','LOCAL_01','LOCAL_12']]
REFS=dict(zip(IDS,['b49086d6d431c4cad7ab367a1e95e4300ac271402ebd1e8eeed6e773f1c23e05','af7a504acfa4a6581993186e072b8b81a7828016721c7b9e5de658727a5f396a','9cf414bf81ef5e0ad19c3520f428a64c26f3ba3fd661528cef42a831f187f4e4']))
LABELS={'brainstem':[13],'cerebellum':[5,6],'fourth_ventricle':[12]}
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def verify(p,h):
    check(p.is_file() and sha(p)==h,'Missing or changed: '+str(p));return p
def rows(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def archives(bridge,exp,pilot):
    for p,h in [(bridge,BRIDGE_SHA),(exp,EXP_SHA),(pilot,PILOT_SHA)]:verify(p,h)
    with zipfile.ZipFile(bridge) as z,zipfile.ZipFile(exp) as e,zipfile.ZipFile(pilot) as p:
        check(all(k.testzip() is None for k in [z,e,p]),'CRC failure')
        s=json.loads(z.read('bridge_summary.json'));l=json.loads(e.read('expansion_lock.json'))
        check(s['status']=='STRUCTURAL_PASS_LOCAL_PROXIMITY_PENDING' and s['n_cases']==3 and s['expansion_lock_zip_sha256']==EXP_SHA,'Bridge status')
        check(l['qc_lock_sha256']==QC_SHA and l['pilot_results_zip_sha256']==PILOT_SHA,'Expansion provenance')
        for n,h in l['output_sha256'].items():check(digest(e.read(n))==h,'Expansion table '+n)
        co=rows(e.read('cohort_155_manifest.csv'));pending=rows(e.read('pending_143_queue.csv'));cm={r['case_id']:r for r in co}
        check(len(co)==len(cm)==155 and len(pending)==len({r['case_id'] for r in pending})==143,'Counts')
        check([r for r in co if r['state']=='PENDING_INFERENCE']==pending and sum(int(r['n_eligible_lesions']) for r in co)==156,'Queue mismatch')
        check([r['case_id'] for r in s['records']]==IDS,'Bridge identities')
        for r in s['records']:
            c=r['case_id'];d=f'cases/{c}/';session='sessions/'+r['session']+'/'
            check(json.loads(z.read(d+'complete.json'))==r,'Record discrepancy '+c)
            check(digest(z.read(d+c+'.nii.gz'))==r['prediction_sha256']==r['cpu_prediction_sha256']==REFS[c],'Prediction hash '+c)
            check(r['input_sha256']==cm[c]['t1c_sha256'] and r['return_code']==0 and r['qc']['spatial_integrity']=='PASS' and r['gpu_peak_bytes']>0,'Record integrity '+c)
            check(r['folds']==list(range(5)) and r['tta'] is True and r['mixed_precision'] is False and r['gpu']=='Tesla T4','Protocol '+c)
            check(r['model_sha256']=='8948c00667e4b2fa96a23cb18a5bd043c365429033d2f20d6702ec85ed2df7b5' and r['nnunet_commit']=='7f1e273fa1021dd2ff00df2ada781ee3133096ef','Model protocol')
            for f,k in [('gpu_bridge.py','bridge_script_sha256'),('cpu_setup.py','cpu_setup_script_sha256')]:check(digest(z.read(session+f))==r[k],'Script hash '+c)
            probe=json.loads(z.read(session+'gpu_probe.log').decode().strip().splitlines()[-1]);check(probe['torch']=='2.1.2+cu118' and probe['cuda']=='11.8' and probe['gpu']=='Tesla T4','GPU probe '+c)
            for name in LABELS:
                dct=r['comparison'][name];check(dct['dice']==1 and all(dct[k]==0 for k in ['xor_voxels','assd_mm','hd95_mm','centroid_mm','volume_change_pct']),'Comparison '+c+' '+name)
        lr=rows(p.read('lesion_reconstruction.csv'));pr=rows(p.read('proximity_all_13_descriptive.csv'))
    return s,l,cm,pending,lr,pr

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for n in ['root','bridge','expansion','pilot','package']:a.add_argument('--'+n,type=Path,required=True)
    a=a.parse_args();root=a.root.resolve();out=a.package.resolve();check(not out.exists(),'Package already exists; preserve it: '+str(out))
    s,l,cm,pending,lr,pr=archives(a.bridge,a.expansion,a.pilot);print('=== ARCHIVE / PROTOCOL: PASS ===',flush=True)
    import numpy as np,nibabel as nib
    from scipy import ndimage as nd
    from scipy.spatial import cKDTree
    def canonical(p,ref=None):
        im=nib.as_closest_canonical(nib.load(str(p)))
        check(im.ndim==3 and np.allclose(im.affine[:3,:3],np.eye(3),atol=1e-4,rtol=0),'Invalid RAS grid '+str(p))
        if ref is not None:check(im.shape==ref.shape and np.allclose(im.affine,ref.affine,atol=1e-4,rtol=0),'Grid mismatch '+str(p))
        return im,np.asarray(im.dataobj)
    def proximity(x,y):
        overlap=int((x&y).sum())
        if overlap:return 0.,overlap
        def surface(b):return np.argwhere(b & ~nd.binary_erosion(b,structure=nd.generate_binary_structure(3,1),border_value=0))
        return float(cKDTree(surface(y)).query(surface(x))[0].min()),0
    lock=json.loads(verify(root/LOCK/'QC_LOCK.json',QC_SHA).read_text());check(lock['status']=='LOCKED','QC status')
    q=rows(verify(root/LOCK/'QC_FINAL_LOCKED.csv',lock['final_qc_sha256']).read_bytes());check(len(q)==36,'QC count')
    verify(root/LOCK/'analysis_sets.csv',lock['analysis_sets_sha256'])
    for r in q:verify(root/r['mask_path'],r['mask_sha256'])
    for n,h in l['output_sha256'].items():verify(root/MAN/n,h)
    for n in ['expansion_lock.json']:
        with zipfile.ZipFile(a.expansion) as z:verify(root/MAN/n,digest(z.read(n)))
    results=[];status=[]
    with tempfile.TemporaryDirectory() as tmp,zipfile.ZipFile(a.bridge) as z:
        for c in IDS:
            m=cm[c];verify(root/m['t1c_path'],m['t1c_sha256']);verify(root/m['seg_path'],m['seg_sha256'])
            ref,_=canonical(root/m['t1c_path']);cpu=verify(root/BASE/'phase2e2_local_audit_v1_0/imported/cases'/c/(c+'.nii.gz'),REFS[c]);gp=Path(tmp)/(c+'.nii.gz');gp.write_bytes(z.read(f'cases/{c}/{c}.nii.gz'));verify(gp,REFS[c]);_,ga=canonical(gp,ref)
            masks={}
            for r in [x for x in q if x['case_id']==c]:
                check(r['prediction_sha256']==REFS[c],'QC prediction '+c);_,b=canonical(root/r['mask_path'],ref);mask=np.isin(ga,LABELS[r['structure']]);check(np.isin(b,[0,1]).all() and np.array_equal(b.astype(bool),mask) and int(mask.sum())==int(r['voxels']),'Locked mask differs '+c);masks[r['structure']]=mask
                status.append({'case_id':c,'structure':r['structure'],'final_qc':r['final_qc'],'mask_identity':'PASS','prediction_sha256':REFS[c]})
            for r in [x for x in lr if x['case_id']==c]:
                lid=r['lesion_id'];_,b=canonical(verify(root/PILOT/'lesion_masks'/(lid+'.nii.gz'),r['mask_sha256']),ref);check(np.isin(b,[0,1]).all() and int(b.sum())==int(r['phase1c_reconstructed_voxels']),'Lesion mask '+lid);les=b.astype(bool)
                for structure in ['brainstem','cerebellum']:
                    original=[x for x in pr if x['lesion_id']==lid and x['structure']==structure];check(len(original)==1,'Proximity row missing '+lid);original=original[0];d,ov=proximity(les,masks[structure]);old=float(original['mri_min_center_distance_mm']);check(abs(d-old)<=1e-6 and ov==int(float(original['mri_overlap_mm3'])),'Historical proximity mismatch '+lid+' '+structure);results.append({'case_id':c,'lesion_id':lid,'structure':structure,'cpu_distance_mm':old,'gpu_distance_mm':d,'absolute_difference_mm':abs(d-old),'overlap_mm3':ov,'status':'PASS'})
            print('PASS:',c,'prediction, masks, locked lesion proximity',flush=True)
    check(len(status)==9 and len(results)==6,'Unexpected bridge audit counts')
    info={'status':'PASS_EXACT_DEVICE_AGREEMENT','utc':datetime.now(timezone.utc).isoformat(),'bridge_sha256':BRIDGE_SHA,'expansion_sha256':EXP_SHA,'pilot_sha256':PILOT_SHA,'qc_lock_sha256':QC_SHA,'local_mask_checks':status,'local_proximity_checks':results,'visual_qc':'Inherited unchanged: exact prediction and locked masks verified; no new anatomical validation','limitations':'Three purposively selected cases; device agreement does not establish segmentation accuracy. Each new case requires QC.'}
    out.parent.mkdir(parents=True,exist_ok=True);fd,tm=tempfile.mkstemp(prefix='.pcm_e5c_',suffix='.zip',dir=out.parent);os.close(fd);tmp=Path(tm)
    try:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_STORED) as z:
            z.writestr('gpu_bridge_local_gate.json',json.dumps(info,indent=2,allow_nan=False)+'\n');z.write(a.expansion,'PCM_PHASE2E5A_EXPANSION_LOCK.zip')
            for i,r in enumerate(pending,1):
                p=verify(root/r['t1c_path'],r['t1c_sha256']);check(p.stat().st_size==int(r['t1c_bytes']),'T1c bytes');z.write(p,'images/'+r['case_id']+'_0000.nii.gz')
                if i%25==0 or i==143:print('T1c packaged:',i,'/143',flush=True)
        with zipfile.ZipFile(tmp) as z:
            check(z.testzip() is None and len(z.namelist())==145,'Package CRC/count')
            for r in pending:check(digest(z.read('images/'+r['case_id']+'_0000.nii.gz'))==r['t1c_sha256'],'Packaged hash mismatch')
        check(not out.exists(),'Output exists');tmp.rename(out)
    finally:
        if tmp.exists():tmp.unlink()
    gate=root/BASE/'phase2e5b_local_gate_v1_0.json'
    if gate.exists():print('Existing gate preserved:',gate)
    else:
        with gate.open('x') as f:json.dump(info,f,indent=2,allow_nan=False)
    print('=== PHASE 2E.5B LOCAL GATE PASS ===');print('3 predictions / 9 masks / 6 lesion proximity comparisons');print('=== PHASE 2E.5C T1C PACKAGE READY ===');print(out);print('Package SHA-256:',sha(out));print('No inference or cloud transfer performed')
if __name__=='__main__':main()
