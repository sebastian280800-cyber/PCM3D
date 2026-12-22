#!/usr/bin/env python3
"""Lock recovered audit provenance and plan remaining inference; no image transfer or inference."""
import argparse,csv,hashlib,io,json,math,shutil,tempfile,zipfile
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter,defaultdict
BASE=Path('derived/brainstem_model/phase2e1_tumorsynth')
LOCK=BASE/'phase2e3c_qc_lock_v1_0'
MAN=BASE/'pilot_12_selection_v1_0/pilot_12_manifest.csv'
CO=Path('derived/vascular_rescue/phase2d0_xuvessel_pilot/phase2d0_xuvessel_FINAL_LOCKED.csv')
EL=Path('derived/objective_cohort/phase1c/phase1c_CORRIDOR_MODEL_ELIGIBLE.csv')
REG=Path('derived/registration_audit/phase1b4')
AUDIT_SHA='cda6bde12a7a1e7c449b3f7a335514ad3787615393a76fa4b1e541e7a78ff87b'
PILOT_SHA='344e22ce5cf7922f14eca6f4321539d429b2594d9c30a0f1abf6b31b0cf8b0e5'
LOCK_SHA='be539d073d753428a1ebf218fbc2d7c052faee70c0c6e2a6ab0a4640e7de214b'
CASE_MAN_SHA='ce0eb55492aaebb40afb3c8a9aa7562521bec495947bb61956dc46b5baaee11d'
EL_SHA='0b4c78464f21b11921160ee5306023e845fd639f6e82dac11229080981d9d187'
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def verified(p,h):
    check(p.is_file() and sha(p)==h,'Missing or changed: '+str(p));return p
def rows(p):
    with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write_csv(p,r):
    check(bool(r),'Empty CSV: '+str(p))
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def paired(co,el,m,pilot):
    def ids(rr):return {(r['case_id'],r['lesion_id']) for r in rr}
    c=ids(co);e=ids(el);mc=ids(m);pc=ids(pilot)
    check(len(co)==len(el)==len(c)==len(e)==156 and c==e,'Locked/eligible lesion sets differ')
    check(len(m)==len(mc)==len({r['case_id'] for r in m})==155,'Invalid case manifest')
    check({x[0] for x in c}=={x[0] for x in mc} and mc<=c,'Case manifest mismatch')
    check(len(pilot)==len(pc)==len({x[0] for x in pc})==12 and pc<=mc,'Pilot case manifest mismatch')
    return c,{x[0] for x in pc}
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--root',type=Path,required=True);a.add_argument('--audit',type=Path,required=True);a.add_argument('--pilot',type=Path,required=True);a.add_argument('--manifest',type=Path);a=a.parse_args();root=a.root.resolve();out=root/BASE/'phase2e5a_expansion_manifest_v1_0'
    check(not out.exists(),'Output exists; preserve it: '+str(out))
    verified(a.audit,AUDIT_SHA);verified(a.pilot,PILOT_SHA)
    with zipfile.ZipFile(a.audit) as z:
        check(z.testzip() is None,'Audit ZIP CRC');check(len(z.namelist())==5,'Audit ZIP member count')
        for n in z.namelist(): verified(root/n,hashlib.sha256(z.read(n)).hexdigest())
    summary=(root/REG/'phase1b4_registration_summary.txt').read_text();check('DECISION GATE: AFFINE_AND_INDEX_SIMILAR' in summary,'Registration decision mismatch')
    headers=rows(root/REG/'brats_header_audit_all_cases.csv');check(len(headers)==len({r['case_id'] for r in headers})==1000 and all(not r['error'] for r in headers),'Header audit mismatch');hmap={r['case_id']:r for r in headers}
    for k in ('canonical_shape','canonical_zooms','canonical_orientation','canonical_affine_hash','canonical_affine_flat'):check(len({r[k] for r in headers})==1,'Nonuniform '+k)
    lock=json.loads(verified(root/LOCK/'QC_LOCK.json',LOCK_SHA).read_text());check(lock['status']=='LOCKED','QC not locked')
    pilot=rows(verified(root/MAN,lock['manifest_sha256']));qc=rows(verified(root/LOCK/'QC_FINAL_LOCKED.csv',lock['final_qc_sha256']));verified(root/LOCK/'analysis_sets.csv',lock['analysis_sets_sha256']);check(len(qc)==36,'QC row count')
    for r in qc:verified(root/r['mask_path'],r['mask_sha256'])
    co=rows(verified(root/CO,lock['locked_cohort_sha256']));el=rows(verified(root/EL,EL_SHA))
    if a.manifest:mp=verified(a.manifest,CASE_MAN_SHA)
    else:
        matches=[p for p in (root/'derived').rglob('phase2d0_pilot_manifest.csv') if p.is_file() and sha(p)==CASE_MAN_SHA];check(bool(matches),'Case manifest not found with original hash; use --manifest PATH');mp=sorted(matches)[0]
    m=rows(mp);c,pids=paired(co,el,m,pilot);pmap={r['case_id']:r for r in pilot};groups=defaultdict(list)
    for x,y in c:groups[x].append(y)
    ordered=sorted(m,key=lambda r:(float(r['volume_cm3']),r['case_id']));output=[];queue=[];new_index=0
    for i,r in enumerate(ordered):
        case=r['case_id'];check(case in hmap,'Case not in header audit '+case);check(math.isfinite(float(r['volume_cm3'])) and float(r['volume_cm3'])>=.5,'Invalid volume '+case)
        d=root/'data/brats/raw/extracted/training/BraTS-MEN-Train'/case;t=d/(case+'-t1c.nii.gz');s=d/(case+'-seg.nii.gz');check(t.is_file() and s.is_file(),'Missing MRI/seg '+case)
        th,sh=sha(t),sha(s);state='PILOT_COMPLETE_QC_LOCKED' if case in pids else 'PENDING_INFERENCE';batch=''
        if case in pids:
            p=pmap[case];check(th==p['t1c_sha256'] and sh==p['brats_seg_sha256'] and t.stat().st_size==int(p['t1c_bytes']),'Pilot input changed '+case)
        else:
            new_index+=1;batch=f'{(new_index-1)//10+1:02d}'
        row=dict(case_id=case,representative_lesion_id=r['lesion_id'],eligible_lesion_ids=';'.join(sorted(groups[case])),n_eligible_lesions=len(groups[case]),representative_volume_cm3=r['volume_cm3'],volume_stratum='small' if i<52 else 'intermediate' if i<104 else 'large',t1c_path=str(t.relative_to(root)),t1c_sha256=th,t1c_bytes=t.stat().st_size,seg_path=str(s.relative_to(root)),seg_sha256=sh,state=state,planned_batch=batch)
        output.append(row)
        if case not in pids:queue.append(row)
        if (i+1)%25==0 or i==154:print('Input hashes:',i+1,'/155',flush=True)
    check(len(output)==155 and len(queue)==143 and sum(r['n_eligible_lesions'] for r in output)==156,'Expansion counts wrong')
    stage=Path(tempfile.mkdtemp(prefix='.e5a_',dir=out.parent))
    try:
        write_csv(stage/'cohort_155_manifest.csv',output);write_csv(stage/'pending_143_queue.csv',queue)
        info=dict(status='MANIFEST_LOCKED_INFERENCE_NOT_STARTED',utc=datetime.now(timezone.utc).isoformat(),n_cases=155,n_lesions=156,pilot_completed=12,pending=143,planned_batch_counts=dict(Counter(r['planned_batch'] for r in queue)),pending_strata=dict(Counter(r['volume_stratum'] for r in queue)),input_bytes=sum(r['t1c_bytes'] for r in queue),audit_zip_sha256=AUDIT_SHA,pilot_results_zip_sha256=PILOT_SHA,qc_lock_sha256=LOCK_SHA,cohort_sha256=lock['locked_cohort_sha256'],case_manifest_sha256=CASE_MAN_SHA,eligible_sha256=EL_SHA,registration_status='REPRODUCED_FROM_RECONSTRUCTED_INPUTS_PASS_WITH_CAUTION',decision='AFFINE_AND_INDEX_SIMILAR',limitations=['Global grid and brain mask correspondence, not local anatomical validation. B04 Dice below 0.85; NMI low.','Pilot results remain unchanged; original missing-report status is retained in their provenance.','Batch numbering is a logistical plan, not a sampling or QC decision. GPU requires separate concordance gate; no inference or upload performed.'],output_sha256={n:sha(stage/n) for n in ['cohort_155_manifest.csv','pending_143_queue.csv']})
        (stage/'expansion_lock.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n');stage.rename(out)
    except BaseException:shutil.rmtree(stage,ignore_errors=True);raise
    print('=== PHASE 2E.5A EXPANSION MANIFEST COMPLETE ===');print('155 cases / 156 lesions / 12 completed pilot / 143 pending');print('Pending T1c GiB:',round(info['input_bytes']/2**30,3));print('Pending strata:',info['pending_strata']);print('Output:',out);print('No inference or transfer performed')
if __name__=='__main__':main()
