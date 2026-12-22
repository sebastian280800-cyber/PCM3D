#!/usr/bin/env python3
"""Reconstruct only the historical Phase 1B.4 input tables from retained evidence.
No reader labels are exported; no inference or image processing is run here.
"""
import argparse, ast, hashlib, io, json, random, re, zipfile
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import numpy as np

ARCHIVE_SHA = '79778d1598b88bda665b135cfa1cac59adcd4a2ee66e3482db4f71fd4b7d4322'
AUDIT_SHA = '63507e9e8c7ef5a5f6ec355169ce492646710d89286a51b66ec3b1005f6aa9f6'
B2 = 'PCM_PHASE1B2_ADJUDICATION_VIEWER_v1_1.py'
B3 = 'PCM_PHASE1B3_ATLAS_ADJUDICATION_v1_1.py'
LOCKED = 'PCM_PHASE1B_BLINDED_READER2_LOCKED.csv'
A_COMP = 'PCM_PHASE1B2_READER_COMPARISON.csv'
B_COMP = 'PCM_PHASE1B3_READER_COMPARISON.csv'
SAMPLE_REL = 'derived/manual_review/phase1b_calibration_review/phase1b_calibration_sample.csv'
KEY_REL = 'derived/manual_review/phase1b3_atlas_adjudication/_LOCKED_KEY_DO_NOT_OPEN_BEFORE_BOTH_READS/PCM_PHASE1B3_INTERNAL_KEY.csv'
INV_REL = 'derived/inventory/brats_case_inventory.csv'
GEO_REL = 'derived/geometry/brats_lesion_geometry.csv'
A_COLS = ['adjudication_id','case_id','lesion_id','phase1b_review_order','_selection_reason']
B_COLS = ['phase1b3_id','case_id','lesion_id','adjudication_id','phase1b_review_order','_phase1b3_reason']


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read_archive(path):
    check(sha(path)==ARCHIVE_SHA, 'Historical recovery ZIP SHA-256 mismatch')
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None, 'ZIP CRC failure')
        return {n:z.read(n) for n in (B2,B3,LOCKED,A_COMP,B_COMP)}


def selection_function(source, filename, function):
    # Execute only audited literal constants and the original selection function.
    tree = ast.parse(source.decode('utf-8'), filename=filename)
    nodes = [n for n in tree.body if
             (isinstance(n, ast.Assign) and all(isinstance(t,ast.Name) and t.id.isupper() for t in n.targets)
              and isinstance(n.value,(ast.Constant,ast.List,ast.Tuple)))
             or (isinstance(n,ast.FunctionDef) and n.name==function)]
    ns = {'pd':pd,'np':np,'random':random}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),filename,'exec'),ns)
    return ns[function]


def recover(archive, inventory, geometry):
    locked = pd.read_csv(io.BytesIO(archive[LOCKED])).sort_values('review_order').reset_index(drop=True)
    check(locked.review_order.tolist()==list(range(1,101)), 'Locked orders not 1..100')
    check(locked.lesion_id.is_unique, 'Duplicate locked lesion identity')
    check(locked.groupby('stratum').size().to_dict()=={'high_core':40,'mid_core':30,'broad_only':30}, 'Strata mismatch')
    check(inventory.case_id.is_unique and len(inventory)==1000, 'Inventory must contain 1000 unique cases')
    check(geometry.lesion_id.is_unique, 'Geometry lesion IDs not unique')
    cols = ['case_id','lesion_id','component_rank_by_core_volume','core_volume_cm3','seg_path']
    sample = locked[['review_order','lesion_id','stratum']].rename(columns={'review_order':'phase1b_review_order','stratum':'review_stratum'})
    sample = sample.merge(geometry[cols],on='lesion_id',how='left',validate='one_to_one',sort=False)
    check(not sample[cols].isna().any().any(), 'Missing Phase 0 lesion geometry for locked sample')
    sample = sample.merge(inventory[['case_id','path_t1c','path_seg']],on='case_id',how='left',validate='many_to_one',sort=False)
    check(not sample[['path_t1c','path_seg']].isna().any().any(), 'Missing inventory paths')
    check(sample.phase1b_review_order.tolist()==list(range(1,101)), 'Merge changed sample order')
    for row in sample.itertuples():
        m=re.fullmatch(r'(BraTS-MEN-\d+-\d+)_L(\d+)',row.lesion_id)
        check(m is not None and m.group(1)==row.case_id and int(m.group(2))==row.component_rank_by_core_volume, f'Geometry identity/rank mismatch: {row.lesion_id}')
        check(Path(row.seg_path).resolve()==Path(row.path_seg).resolve(), f'Geometry/inventory segmentation path mismatch: {row.lesion_id}')
        check(np.isfinite(row.core_volume_cm3) and row.core_volume_cm3>0, f'Invalid volume: {row.lesion_id}')
    sample['component_rank_by_core_volume']=sample.component_rank_by_core_volume.astype(int)
    sample=sample.drop(columns='seg_path')
    a,ac=selection_function(archive[B2],B2,'select_cases')(sample)
    a=a[A_COLS]
    b,bc=selection_function(archive[B3],B3,'build_selection')(a,sample)
    b=b[B_COLS]
    ar=pd.read_csv(io.BytesIO(archive[A_COMP]))
    br=pd.read_csv(io.BytesIO(archive[B_COMP]))
    check(len(a)==30 and a.adjudication_id.tolist()==ar.adjudication_id.tolist(), 'Phase 1B.2 ID sequence mismatch')
    check(len(b)==12 and b.case_id.nunique()==12 and b.phase1b3_id.tolist()==br.phase1b3_id.tolist(), 'Phase 1B.3 ID sequence mismatch')
    check(b.adjudication_id.tolist()==br.prior_A_id.tolist(), 'B-to-A correspondence mismatch')
    reasons=b._phase1b3_reason.replace({'prior_hard_binary_disagreement':'prior_hard_disagreement'})
    check(reasons.tolist()==br.selection_type.tolist(), 'B selection type mismatch')
    return sample,a,b,ac,bc


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',required=True,type=Path)
    ap.add_argument('--evidence',required=True,type=Path)
    ap.add_argument('--audit-script',required=True,type=Path)
    args=ap.parse_args(); root=args.root.expanduser().resolve()
    archive=read_archive(args.evidence)
    check(sha(args.audit_script)==AUDIT_SHA, 'Original Phase 1B.4 script SHA-256 mismatch')
    inv=root/INV_REL; geo=root/GEO_REL
    inventory=pd.read_csv(inv); geometry=pd.read_csv(geo)
    sample,a,b,ac,bc=recover(archive,inventory,geometry)
    # All inventory MRI paths must be readable by the original audit.
    missing=[str(p) for p in inventory.path_t1c if not Path(str(p)).is_file()]
    check(not missing, f'Missing MRI paths: {len(missing)}; first: {missing[:3]}')
    for p in sample.path_seg:
        check(Path(p).is_file(), f'Missing calibration segmentation: {p}')
    atlas=root/'atlases/sri24_stripped'
    check(any(p.is_file() for pat in ('*.nii','*.nii.gz') for p in atlas.rglob(pat)), 'No local stripped atlas; do not trigger a download')
    # Preflight both destination files: never overwrite an existing table.
    targets=[(root/SAMPLE_REL,sample),(root/KEY_REL,b)]
    out=root/'derived/registration_audit/phase2e4c_reconstructed_inputs_v1_0'
    targets.append((out/'PCM_PHASE1B2_INTERNAL_KEY_RECONSTRUCTED.csv',a))
    for p,df in targets:
        if p.exists():
            check(p.read_bytes()==df.to_csv(index=False).encode('utf-8'), f'Refusing to overwrite existing nonidentical table: {p}')
    for p,df in targets:
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            with p.open('x',encoding='utf-8',newline='') as f: f.write(df.to_csv(index=False))
    provenance={'status':'RECONSTRUCTED_INPUTS_NOT_ORIGINAL_FILES','utc':datetime.now(timezone.utc).isoformat(),
                'evidence_sha256':ARCHIVE_SHA,'original_audit_script_sha256':AUDIT_SHA,
                'inventory_sha256':sha(inv),'geometry_sha256':sha(geo),'sample_n':len(sample),'a_n':len(a),'b_n':len(b),
                'b_to_a_matches':12,'a_controls':ac,'b_controls':bc,
                'outputs':{str(p.relative_to(root)):sha(p) for p,_ in targets},
                'limitations':['Phase 1B sample is a minimal reconstructed metadata table, not the original complete CSV.',
                'A-to-lesion mapping reconstructed from original selection code and retained locked review order; original keys absent.',
                'No reader labels used in exported audit inputs. No historical image hashes available for all cases.']}
    prov=out/'reconstruction_provenance.json'
    if not prov.exists():
        with prov.open('x',encoding='utf-8') as f: json.dump(provenance,f,indent=2);f.write('\n')
    print(b.to_string(index=False))
    print('\n=== PHASE 2E.4C HISTORICAL INPUT RECONSTRUCTION COMPLETE ===')
    print('100 locked lesions / 30 A identities / 12 B identities / 12 B-to-A matches')
    print('1000 inventory T1c paths and 100 calibration segmentation paths: PASS')
    print('Provenance:',prov)
    print('Original registration audit: READY, not yet executed')

if __name__=='__main__': main()
