#!/usr/bin/env python3
"""Phase 2E.3c: lock investigator-approved QC; inventory Phase 2E.4 inputs.
Does not modify source masks, perform inference, or assume atlas label IDs.
Default is preview only; explicit approval or reviewed CSV required to lock.
"""
raise RuntimeError("Private pilot identifiers were replaced. Restore the verified original outside Git before execution.")
import argparse, csv, hashlib, json, os, shutil, tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

STRUCTURES = {'brainstem': (13,), 'cerebellum': (5,6), 'fourth_ventricle': (12,)}
ALLOWED = {'ACCEPT','ACCEPT_WITH_CAUTION','REJECT'}
CASES = ['BraTS-MEN-'+x+'-000' for x in ('LOCAL_02','LOCAL_03','LOCAL_04','LOCAL_05','LOCAL_01','LOCAL_06','LOCAL_07','LOCAL_08','LOCAL_09','LOCAL_10','LOCAL_11','LOCAL_12')]
PROPOSAL_SHA = 'b6b4f59f500daf8291eb5628a0760f4190a6d3c42d1a0ada83935cbd49541bd2'
EVIDENCE = {'phase2e2_local_audit_v1_0/QC_figures/BraTS-MEN-LOCAL_12-000_QC.png': 'eafef54eab56205a2d44cc9f7d21981bb2a8c43e37581eb636fef860e5c83513', 'phase2e2_local_audit_v1_0/QC_figures/BraTS-MEN-LOCAL_05-000_QC.png': '457a22fddcb336bc590e41eac4221b7468b04ff77fb6cc36c2b9b84eb9cea3e2', 'phase2e2_local_audit_v1_0/QC_figures/BraTS-MEN-LOCAL_10-000_QC.png': '068411f7a576e293c5c3161630f35ce92923b52188f4d3514f3e6332179dbbb4', 'phase2e2_local_audit_v1_0/QC_figures/BraTS-MEN-LOCAL_04-000_QC.png': '42e43387c49ea554c793a28a40a6aec6441f83633a521bb0842bd49b48393567', 'phase2e2_local_audit_v1_0/QC_figures/BraTS-MEN-LOCAL_07-000_QC.png': '355e7134a6ee4fb5d2ca2b804fabab004a91acfa7f7b5e666bc27beb24ab412a', 'phase2e2_local_audit_v1_0/QC_figures/BraTS-MEN-LOCAL_01-000_QC.png': '81adf8de61f92a4bbf2d8cb910e425718f7410845f2be81080e1605802027f00', 'phase2e2_local_audit_v1_0/QC_figures/BraTS-MEN-LOCAL_06-000_QC.png': '1681fa9d92eb715bf1892a3d07b434ff15507a82c2f0be0556e050077da66bf2', 'phase2e2_local_audit_v1_0/QC_figures/BraTS-MEN-LOCAL_08-000_QC.png': 'd0a766e3815e597614823238ad1e18a9b809511a4250c7eb8215deb9583bd96d', 'phase2e2_local_audit_v1_0/QC_figures/BraTS-MEN-LOCAL_03-000_QC.png': 'c7492d2cac469353e994fe366dc029d55d3a2517ec018396678b701fdbf6ff29', 'phase2e2_local_audit_v1_0/QC_figures/BraTS-MEN-LOCAL_02-000_QC.png': '75a614c1affea9be8d9b5a624fcf18d4c43e045164dcdcbac6f3753ac14f5673', 'phase2e2_local_audit_v1_0/QC_figures/BraTS-MEN-LOCAL_11-000_QC.png': '3681f2f17a6ed20b049c381cd201b234c597355b3307ddefdc060f524c551aff', 'phase2e2_local_audit_v1_0/QC_figures/BraTS-MEN-LOCAL_09-000_QC.png': '0da2d4bbe40fd07e4ccf72eab64c5958fb708b3fb487d3725319210984cca9c7', 'phase2e2_local_audit_v1_0/structure_measurements.csv': '47862d6825ce3b0b561f8f72c7c5fa3dc13554c9d1737a5e1fcfa9e40c748ba1', 'phase2e2_local_audit_v1_0/reference_proximity.csv': 'fc28ff4daa8941a07bcf40dcf343932e26e363dcea75b461fa35af8389f731fb', 'phase2e2_local_audit_v1_0/model_tumor_diagnostic.csv': 'f8b6a621b86d2d9a4280899849153cb67cd9c38967ea7982ea660fa43a80f47f', 'phase2e2_local_audit_v1_0/manual_qc_queue.csv': '385b3ec618b5b681668ad2b94d94ceb1a6d428aee90f698c59e2c8d36da2d39f', 'phase2e2_local_audit_v1_0/case_provenance.csv': '1fff4fff21de3228450901359a881a663a52c4ef653d765ddb2c1cdefca30325', 'phase2e2_local_audit_v1_0/audit_summary.json': 'f29e1774beb1a1d855a45b0faca0cef4ff6366af1da4c6ec8c96f34dbc5f201a', 'phase2e3_targeted_qc_v1_0/BraTS-MEN-LOCAL_04-000_brainstem_overlap.png': 'decfba0a630efc08a1cfe89dbf992e44b8da5f8103cd9331adf65de3303f5e13', 'phase2e3_targeted_qc_v1_0/BraTS-MEN-LOCAL_07-000_cerebellum_overlap.png': '2768cc78cbcc1572fef9028704489e9a91949f26ff3f7af72b27ce67f20af965', 'phase2e3_targeted_qc_v1_0/BraTS-MEN-LOCAL_05-000_cerebellum_overlap.png': 'fa2327e78bee7b821f8f1c1edc3f9518043fbc401c7c67218de8c09f43a5024b', 'phase2e3_targeted_qc_v1_0/BraTS-MEN-LOCAL_07-000_brainstem_overlap.png': '99c136cd8681c0aa721c7ab23ec4ba9ea93ac4ddc345b700fe5af9b4ac7a96f6', 'phase2e3_targeted_qc_v1_0/BraTS-MEN-LOCAL_10-000_caudal.png': '066d4465d0ee26b1eed87f3046ee27b56b7e162ef762c7b6f2a1ff9a8dcc0b3f', 'phase2e3_targeted_qc_v1_0/BraTS-MEN-LOCAL_05-000_brainstem_overlap.png': 'dbd17e54739fac292edb8517352f5a81e5dad7f9683340d265f35fd5423ab0a1', 'phase2e3_targeted_qc_v1_0/BraTS-MEN-LOCAL_04-000_cerebellum_overlap.png': '094806c7fe6b714a71a1d58fbb841c70f473bbc1eb3617f0f94e0fce24c9d662'}

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def read_csv(p):
    with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def write_csv(p,rows,fields=None):
    with Path(p).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)

def write_json(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')

def indexed(rows):
    require(len(rows)==12 and {r['case_id'] for r in rows}==set(CASES),'Unexpected case set / duplicates')
    return {r['case_id']:r for r in rows}

def validate_tables(proposal,queue,provenance,manifest,reviewed=None):
    p,q,v,m=map(indexed,(proposal,queue,provenance,manifest))
    r=indexed(reviewed) if reviewed is not None else None
    decisions=[]
    for c in CASES:
        for k in ('case_id','stratum','lesion_id'):
            require(p[c][k]==q[c][k]==v[c][k]==m[c][k],f'{c}: {k} mismatch')
        require(float(p[c]['locked_lesion_volume_cm3'])==float(q[c]['locked_lesion_volume_cm3'])==float(v[c]['locked_lesion_volume_cm3'])==float(m[c]['lesion_volume_cm3']),f'{c}: volume mismatch')
        require(p[c]['flags']==q[c]['flags'] and p[c]['qc_figure']==q[c]['qc_figure'],f'{c}: review provenance mismatch')
        require(v[c]['spatial_integrity']=='PASS' and v[c]['input_sha256']==m[c]['t1c_sha256'] and v[c]['brats_seg_sha256']==m[c]['brats_seg_sha256'],f'{c}: source provenance mismatch')
        if r is not None:
            require(r[c]['lesion_id']==p[c]['lesion_id'],f'{c}: reviewed lesion mismatch')
        for s in STRUCTURES:
            proposed=p[c][f'proposed_{s}_qc']
            final=r[c][f'{s}_qc'].strip() if r is not None else proposed
            require(proposed in ALLOWED and final in ALLOWED,f'{c}/{s}: pending or invalid status')
            notes=r[c].get('notes','').strip() if r is not None else ''
            require(final==proposed or notes,f'{c}/{s}: changes require notes')
            decisions.append({'case_id':c,'lesion_id':p[c]['lesion_id'],'stratum':p[c]['stratum'],'locked_lesion_volume_cm3':p[c]['locked_lesion_volume_cm3'],'structure':s,'proposed_qc':proposed,'final_qc':final,'strict_include':int(final=='ACCEPT'),'expanded_include':int(final!='REJECT'),'interface_flag':p[c].get(s+'_interface_flag','NOT_SPECIFICALLY_ASSESSED'),'proposal_rationale':p[c]['proposal_rationale'],'investigator_notes':notes,'prediction_sha256':v[c]['prediction_sha256']})
    return decisions

def summary(rows):
    out={}
    for s in STRUCTURES:
        ss=[r for r in rows if r['structure']==s];counts=Counter(r['final_qc'] for r in ss)
        out[s]={k:counts[k] for k in sorted(ALLOWED)}
        out[s]['strict_n']=sum(r['strict_include'] for r in ss);out[s]['expanded_n']=sum(r['expanded_include'] for r in ss)
    return out

def verify_masks(root,audit,provenance):
    import numpy as np
    import nibabel as nib
    rows=[]
    for r in provenance:
        c=r['case_id'];src=root/'data/brats/raw/extracted/training/BraTS-MEN-Train'/c
        pp=audit/'imported/cases'/c/(c+'.nii.gz'); mp=src/(c+'-t1c.nii.gz'); rp=src/(c+'-seg.nii.gz')
        for p,k in [(pp,'prediction_sha256'),(mp,'input_sha256'),(rp,'brats_seg_sha256')]:require(sha(p)==r[k],f'{c}: {k} mismatch')
        pred=nib.load(pp);mri=nib.load(mp);ref=nib.load(rp)
        for img in (mri,ref):require(img.shape==pred.shape and np.allclose(img.affine,pred.affine,rtol=0,atol=1e-4),f'{c}: grid mismatch')
        arr=np.asarray(pred.dataobj)
        for s,labels in STRUCTURES.items():
            p=audit/'masks'/f'{c}_{s}.nii.gz';im=nib.load(p);b=np.asarray(im.dataobj)
            require(im.shape==pred.shape and np.allclose(im.affine,pred.affine,rtol=0,atol=1e-4),f'{c}/{s}: mask grid mismatch')
            require(np.array_equal(b,np.isin(arr,labels)),f'{c}/{s}: mask differs from original prediction')
            rows.append({'case_id':c,'structure':s,'mask_path':str(p.relative_to(root)),'mask_sha256':sha(p),'voxels':int(np.count_nonzero(b))})
            del b
        del arr
        print('MASK INTEGRITY PASS',c,flush=True)
    return rows

def inventory(root,manifest):
    """Candidate paths only. No inferred labels, transforms or lesion correspondence."""
    rows=[];ids=[r['lesion_id'].lower() for r in manifest];cases=[r['case_id'].lower() for r in manifest]
    atlas_terms=('lpba','sri24','sri_24','sri-24','atlas','brainstem','cerebell','cerebel','pontine','pons')
    table_terms=('lesion','component','corridor','ray','transform','registration','lpba','atlas','phenotype','canonical')
    skip={'raw','__pycache__','.git','.venv','node_modules','phase2e1_tumorsynth','vascular_rescue'}
    for folder,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=sorted(d for d in dirs if d not in skip and not d.startswith('.'))
        for name in sorted(files):
            p=Path(folder)/name;rel=str(p.relative_to(root));n=name.lower();path=rel.lower();kind=None
            if n.endswith(('.nii','.nii.gz','.mgz','.mgh','.nrrd')):
                if any(i in path for i in ids):kind='LESION_ID_MATCH_CANDIDATE'
                elif any(i in path for i in cases) and any(t in path for t in ('lesion','component','mask','core')):kind='CASE_MASK_CANDIDATE'
                elif any(t in path for t in atlas_terms):kind='ATLAS_OR_ANATOMY_CANDIDATE'
            elif n.endswith(('.csv','.tsv','.json','.txt','.mat','.h5','.tfm','.lta','.xfm','.npy','.npz','.xlsx')) and any(t in n for t in table_terms):kind='MAPPING_OR_GEOMETRY_CANDIDATE'
            if kind:rows.append({'kind':kind,'path':rel,'bytes':p.stat().st_size})
    # Explicit known cohort provenance, even though vascular_rescue was pruned.
    p=root/'derived/vascular_rescue/phase2d0_xuvessel_pilot/phase2d0_xuvessel_FINAL_LOCKED.csv'
    if p.is_file():rows.append({'kind':'LOCKED_COHORT','path':str(p.relative_to(root)),'bytes':p.stat().st_size})
    scripts=root.parent/'Scrips'
    if scripts.is_dir():
        for p in sorted(scripts.rglob('*.py')):
            n=p.name.lower()
            if any(t in n for t in table_terms+('phase1','phase_1','phase2a','phase2b')):rows.append({'kind':'PRIOR_PIPELINE_SCRIPT_CANDIDATE','path':str(p.relative_to(root.parent)),'bytes':p.stat().st_size})
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,required=True);ap.add_argument('--proposal',type=Path);ap.add_argument('--reviewer');g=ap.add_mutually_exclusive_group();g.add_argument('--approve-proposals',action='store_true');g.add_argument('--reviewed-csv',type=Path);a=ap.parse_args()
    root=a.root.resolve();base=root/'derived/brainstem_model/phase2e1_tumorsynth';audit=base/'phase2e2_local_audit_v1_0';target=base/'phase2e3_targeted_qc_v1_0';proposal=a.proposal or target/'PCM_PHASE2E3_QC_PROPOSAL_v1_0.csv';out=base/'phase2e3c_qc_lock_v1_0'
    require(sha(proposal)==PROPOSAL_SHA,'Original proposal checksum mismatch; supply the unmodified proposal')
    for rel,h in EVIDENCE.items():require(sha(base/rel)==h,'Reviewed evidence differs from uploaded copy: '+rel)
    manifestpath=base/'pilot_12_selection_v1_0/pilot_12_manifest.csv'; selection=json.loads((manifestpath.parent/'pilot_12_selection.json').read_text());auditmeta=json.loads((audit/'audit_summary.json').read_text())
    require(sha(manifestpath)==auditmeta['manifest_sha256'],'Pilot manifest changed')
    locked=root/'derived/vascular_rescue/phase2d0_xuvessel_pilot/phase2d0_xuvessel_FINAL_LOCKED.csv';require(sha(locked)==selection['locked_cohort_sha256'],'Original locked cohort changed')
    manifest=read_csv(manifestpath);provenance=read_csv(audit/'case_provenance.csv');proposalrows=read_csv(proposal)
    rows=validate_tables(proposalrows,read_csv(audit/'manual_qc_queue.csv'),provenance,manifest,read_csv(a.reviewed_csv) if a.reviewed_csv else None)
    sums=summary(rows);print(json.dumps(sums,indent=2));print('=== QC EVIDENCE AND COHORT: PASS ===')
    if not (a.approve_proposals or a.reviewed_csv):print('PREVIEW ONLY; no QC decisions locked.');return
    require(bool(a.reviewer and a.reviewer.strip()),'Specify actual approving investigator with --reviewer')
    require(not out.exists(),'QC lock already exists; preserve immutable version')
    stamp=datetime.now(timezone.utc).isoformat();mode='INVESTIGATOR_ADOPTED_PROPOSALS' if a.approve_proposals else 'INVESTIGATOR_REVIEWED_CSV'
    masks=verify_masks(root,audit,provenance);idx={(r['case_id'],r['structure']):r for r in masks}
    for r in rows:r.update({'reviewer':a.reviewer.strip(),'approved_utc':stamp,'approval_mode':mode,**{k:v for k,v in idx[(r['case_id'],r['structure'])].items() if k not in ('case_id','structure')}})
    candidates=inventory(root,manifest)
    stage=Path(tempfile.mkdtemp(prefix='phase2e3c_staging_',dir=base))
    try:
        write_csv(stage/'QC_FINAL_LOCKED.csv',rows)
        write_csv(stage/'atlas_lesion_input_inventory.csv',candidates,['kind','path','bytes'])
        write_csv(stage/'analysis_sets.csv',[{k:r[k] for k in ('case_id','lesion_id','structure','final_qc','strict_include','expanded_include','interface_flag')} for r in rows])
        shutil.copy2(proposal,stage/'original_qc_proposal.csv')
        if a.reviewed_csv:shutil.copy2(a.reviewed_csv,stage/'investigator_reviewed.csv')
        write_json(stage/'QC_LOCK.json',{'status':'LOCKED','reviewer':a.reviewer.strip(),'approved_utc':stamp,'approval_mode':mode,'n_cases':12,'n_decisions':36,'counts':sums,'manifest_sha256':sha(manifestpath),'locked_cohort_sha256':sha(locked),'proposal_sha256':PROPOSAL_SHA,'reviewed_csv_sha256':sha(a.reviewed_csv) if a.reviewed_csv else None,'evidence_sha256':EVIDENCE,'final_qc_sha256':sha(stage/'QC_FINAL_LOCKED.csv'),'analysis_sets_sha256':sha(stage/'analysis_sets.csv'),'inventory_sha256':sha(stage/'atlas_lesion_input_inventory.csv'),'inventory_candidates':len(candidates),'limitations':'Investigator-approved research QC of available cuts, not validated anatomical accuracy. REJECT excludes structure-dependent metrics only. CAUTION cases remain sensitivity analysis only; interface flags retained. No mask edits or atlas/lesion correspondence inferred. Candidate inventory is not a spatial validation.'})
        stage.rename(out)
    except Exception:
        print('Incomplete lock staging:',stage);raise
    print('=== PHASE 2E.3C QC LOCK COMPLETE ===');print('12 cases / 36 decisions / 36 masks verified');print('PHASE 2E.4 candidate files:',len(candidates));print('Output:',out)

if __name__=='__main__':main()
