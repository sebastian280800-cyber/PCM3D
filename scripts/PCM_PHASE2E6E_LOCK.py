import argparse,csv,hashlib,json,pathlib,datetime,collections
p=argparse.ArgumentParser(); p.add_argument('--root',required=True,type=pathlib.Path); p.add_argument('--proposal',required=True,type=pathlib.Path); p.add_argument('--reviewer',required=True); p.add_argument('--approve',action='store_true'); a=p.parse_args()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
assert sha(a.proposal)=='76e078f8d3e6ab2f90ef7a900d2aec08a9ea55972f8b9f0375fccb13e2518d87','Proposal hash mismatch'
with a.proposal.open() as f: rows=list(csv.DictReader(f))
assert len(rows)==465 and len({(r['case_id'],r['structure']) for r in rows})==465
root=a.root.resolve(); base=root/'derived/brainstem_model/phase2e1_tumorsynth'; out=base/'phase2e6e_final_qc_lock_v1_0'
for r in rows:
 path=(root/r['mask_path']).resolve(); assert path.is_relative_to(root) and sha(path)==r['mask_sha256'],str(path)
print('PASS: 465 actual mask hashes')
if not a.approve: print('Dry run only; no lock written'); raise SystemExit(0)
assert a.reviewer.strip(); assert not out.exists(), 'Output already exists; refusing overwrite'
now=datetime.datetime.now(datetime.timezone.utc).isoformat(); counts=collections.defaultdict(collections.Counter)
for r in rows:
 s=r['proposed_qc']; assert s in ('ACCEPT','ACCEPT_WITH_CAUTION','REJECT')
 if r['approval']=='PREVIOUSLY_APPROVED': assert r['final_qc']==s
 else: r['approval']='INVESTIGATOR_ADOPTED_PROPOSAL'
 r.update(final_qc=s,strict_include=str(int(s=='ACCEPT')),expanded_include=str(int(s!='REJECT'))); counts[r['structure']][s]+=1
out.mkdir(parents=True); dest=out/'QC_FINAL_LOCKED_465.csv'
with dest.open('x') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
meta=dict(status='LOCKED',reviewer=a.reviewer,approved_utc=now,proposal_sha256=sha(a.proposal),final_qc_sha256=sha(dest),n_masks=465,counts=counts,limitations='Conservative historical proposals adopted; 414 expansion structures not newly visually reviewed during harmonization. Not manual ground truth. Pilot decisions preserved. Structure-specific exclusions only.')
(out/'QC_LOCK.json').write_text(json.dumps(meta,indent=2)); print(json.dumps(meta,indent=2)); print(out)
