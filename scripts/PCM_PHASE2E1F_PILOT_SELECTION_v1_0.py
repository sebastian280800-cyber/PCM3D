#!/usr/bin/env python3
"""Select a deterministic 12-case volume-stratified pilot, including prior anchor.
No inference, no cloud transfer. Optionally package the 11 new T1c files locally.
"""
raise RuntimeError("Private pilot identifiers were replaced. Restore the verified original outside Git before execution.")
import argparse, csv, hashlib, json, math, zipfile
from pathlib import Path

ANCHOR = 'BraTS-MEN-LOCAL_01-000'
ANCHOR_SHA = 'b93bf322cc7f8404019c77ca69ef1deff9ecc37dff1e93e1c23039c12295b670'
STRATA = ('small','intermediate','large')

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()

def read_csv(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def select(rows):
    require(len(rows)==155, 'Expected 155 case-level manifest rows')
    require(len({r['case_id'] for r in rows})==155, 'Manifest has duplicate cases')
    for r in rows:
        v = float(r['volume_cm3'])
        require(math.isfinite(v) and v>=0.5, f'Invalid eligible lesion volume: {r}')
    ordered = sorted(rows,key=lambda r:(float(r['volume_cm3']),r['case_id']))
    require(sum(r['case_id']==ANCHOR for r in rows)==1, 'Anchor missing')
    # Equal-frequency rank strata: 52, 52, 51. Ties ordered by case ID.
    groups = [ordered[:52],ordered[52:104],ordered[104:]]
    selected, summaries = [], []
    for name,group in zip(STRATA,groups):
        positions = [round(i*(len(group)-1)/3) for i in range(4)]
        anchor_positions = [i for i,r in enumerate(group) if r['case_id']==ANCHOR]
        if anchor_positions:
            a = anchor_positions[0]
            if a not in positions:
                closest = min(range(4),key=lambda i:(abs(positions[i]-a),i))
                positions[closest] = a
        summaries.append({'stratum':name,'n':len(group),'min_volume_cm3':float(group[0]['volume_cm3']),'max_volume_cm3':float(group[-1]['volume_cm3'])})
        for j in sorted(positions):
            r=group[j]
            selected.append({'stratum':name,'rank_in_stratum':j+1,'case_id':r['case_id'],'lesion_id':r['lesion_id'],'sample_id':r['sample_id'],'lesion_volume_cm3':float(r['volume_cm3']),'status':'EXISTING_ANCHOR' if r['case_id']==ANCHOR else 'PENDING_INFERENCE'})
    require(len(selected)==12 and len({r['case_id'] for r in selected})==12,'Selection invalid')
    return selected,summaries

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--manifest',type=Path,help='Override location of phase2d0_pilot_manifest.csv')
    p.add_argument('--package',action='store_true',help='Create local ZIP of 11 new T1c images only')
    args=p.parse_args(); root=args.root.resolve()
    base=root/'derived/vascular_rescue/phase2d0_xuvessel_pilot'
    locked=base/'phase2d0_xuvessel_FINAL_LOCKED.csv'
    require(locked.is_file(),f'Missing locked cohort: {locked}')
    manifest=args.manifest or base/'phase2d0_pilot_manifest.csv'
    if not manifest.is_file() and args.manifest is None:
        candidates=sorted((root/'derived').rglob('phase2d0_pilot_manifest.csv'))
        require(len(candidates)==1,f'Expected one manifest; found {candidates}. Supply --manifest PATH')
        manifest=candidates[0]
    require(manifest.is_file(),f'Missing manifest: {manifest}')
    m,l=read_csv(manifest),read_csv(locked)
    require(len(l)==156 and len({r['case_id'] for r in l})==155,'Locked cohort differs from expected 156 lesions / 155 cases')
    require({r['case_id'] for r in m}=={r['case_id'] for r in l},'Case set mismatch with locked cohort')
    require(all((r['case_id'],r['lesion_id']) in {(x['case_id'],x['lesion_id']) for x in l} for r in m),'Manifest lesion IDs do not match locked cohort')
    selected,strata=select(m)
    data=root/'data/brats/raw/extracted/training/BraTS-MEN-Train'
    require(data.is_dir(),f'Missing data folder: {data}')
    sources={}
    for r in selected:
        case=r['case_id']; path=data/case/f'{case}-t1c.nii.gz'; ref=data/case/f'{case}-seg.nii.gz'
        require(path.is_file() and ref.is_file(),f'Missing T1c or BraTS annotation for {case}')
        sources[case]=path
        r['t1c_sha256']=sha(path); r['t1c_bytes']=path.stat().st_size
        r['brats_seg_sha256']=sha(ref)
        if case==ANCHOR: require(r['t1c_sha256']==ANCHOR_SHA,'Anchor T1c checksum mismatch')
    out=root/'derived/brainstem_model/phase2e1_tumorsynth/pilot_12_selection_v1_0'
    out.mkdir(parents=True,exist_ok=True)
    csvpath=out/'pilot_12_manifest.csv'; reportpath=out/'pilot_12_selection.json'
    with csvpath.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(selected[0])); w.writeheader(); w.writerows(selected)
    report={'selection_rule':'Case-level manifest volume rank strata (52/52/51); four evenly spaced rank positions per stratum; anchor replaces closest position in its stratum if necessary','volume_definition':'volume_cm3 from existing case-level Phase 2D manifest; not sum of all case annotations','cohort_cases':155,'cohort_lesions':156,'selected_cases':12,'new_inferences':11,'anchor':ANCHOR,'strata':strata,'source_manifest':str(manifest),'source_manifest_sha256':sha(manifest),'locked_cohort_sha256':sha(locked),'selected':selected,'limitations':'Purposive feasibility sample, not random or representative for population inference. Volume is not a surrogate for brainstem contact or deformation.'}
    reportpath.write_text(json.dumps(report,indent=2)+'\n')
    print('=== LOCKED COHORT AND FILES: PASS ===')
    for s in strata: print(s)
    print('\n=== 12-CASE PILOT ===')
    for r in selected: print(f"{r['stratum']:13} {r['case_id']}  {r['lesion_volume_cm3']:8.3f} cm3  {r['status']}")
    if args.package:
        dest=out/'PCM_PHASE2E1F_11_NEW_T1C.zip'; tmp=dest.with_suffix('.zip.part')
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED) as z:
            z.write(csvpath,csvpath.name); z.write(reportpath,reportpath.name)
            for r in selected:
                if r['case_id']!=ANCHOR:
                    z.write(sources[r['case_id']],f"images/{r['case_id']}_0000.nii.gz")
        with zipfile.ZipFile(tmp) as z:
            require(z.testzip() is None,'ZIP CRC failure')
            require(len(z.namelist())==13,'Unexpected ZIP file count')
        tmp.replace(dest)
        print('ZIP:',dest); print('ZIP SHA256:',sha(dest)); print('ZIP MB:',round(dest.stat().st_size/1e6,2))
    print('Output:',out)
    print('=== PILOT SELECTION COMPLETE ===')

if __name__=='__main__': main()
