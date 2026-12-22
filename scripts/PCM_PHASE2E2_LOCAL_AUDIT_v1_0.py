#!/usr/bin/env python3
"""Phase 2E.2: independent local audit, no registration, resampling or inference.
All-nonzero and per-label whole-case BraTS reference, NOT locked lesion masks.
Anatomical acceptance requires manual review. Existing results never overwritten.
"""
raise RuntimeError("Private pilot identifiers were replaced. Restore the verified original outside Git before execution.")
import argparse,csv,hashlib,json,zipfile,shutil,tempfile,sys
from pathlib import Path,PurePosixPath
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ANCHOR='BraTS-MEN-LOCAL_01-000'
ANCHOR_SHA='af7a504acfa4a6581993186e072b8b81a7828016721c7b9e5de658727a5f396a'
MODEL='8948c00667e4b2fa96a23cb18a5bd043c365429033d2f20d6702ec85ed2df7b5'
COMMIT='7f1e273fa1021dd2ff00df2ada781ee3133096ef'
CASES=['BraTS-MEN-'+x+'-000' for x in ['LOCAL_02','LOCAL_03','LOCAL_04','LOCAL_05','LOCAL_01','LOCAL_06','LOCAL_07','LOCAL_08','LOCAL_09','LOCAL_10','LOCAL_11','LOCAL_12']]
STRUCT={'brainstem':(13,), 'cerebellum':(5,6), 'fourth_ventricle':(12,), 'predicted_tumor':(18,)}
S6=ndi.generate_binary_structure(3,1)

def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def digest(b): return hashlib.sha256(b).hexdigest()
def js(p,obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def table(p,rows):
    check(bool(rows),'Empty table '+str(p))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def read_csv(p):
    with p.open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def config_check(cfg,row,pred_sha,anchor=False):
    expected={'case_id':row['case_id'],'input_sha256':row['t1c_sha256'],'model_sha256':MODEL,'nnunet_commit':COMMIT,'folds':list(range(5)),'tta':True,'mixed_precision':False,'device':'cpu','modality':'T1c','return_code':0,'prediction_sha256':pred_sha}
    for k,v in expected.items(): check(cfg.get(k)==v,f"{row['case_id']}: configuration mismatch: {k}")
    if not anchor: check(cfg.get('qc',{}).get('spatial_integrity')=='PASS','Cloud QC failed '+row['case_id'])
    check(np.isfinite(float(cfg['runtime_seconds'])) and float(cfg['runtime_seconds'])>0,'Invalid runtime')

def unpack(zpath,base,stage,rows):
    # Only allow known metadata and known case outputs; never extract arbitrary paths.
    allowed={'pilot_12_manifest.csv','pilot_12_selection.json','batch_status.json'}
    new={r['case_id']:r for r in rows if r['case_id']!=ANCHOR}
    with zipfile.ZipFile(zpath) as z:
        names=z.namelist(); check(len(set(names))==len(names),'Duplicate ZIP members')
        check(sum(i.file_size for i in z.infolist())<100*1024**2,'Unexpected archive size')
        for n in names:
            p=PurePosixPath(n)
            check(n in allowed or (len(p.parts)==3 and p.parts[0]=='cases' and p.parts[1] in new and (p.name==p.parts[1]+'.nii.gz' or p.name=='complete.json' or (p.name.startswith(('attempt_','inference_')) and p.suffix in ('.json','.log')))),f'Unexpected ZIP member {n}')
        check(z.testzip() is None,'ZIP CRC failure')
        for n in ['pilot_12_manifest.csv','pilot_12_selection.json']:
            check(z.read(n)==(base/'pilot_12_selection_v1_0'/n).read_bytes(),'Manifest/selection differs from local locked copy: '+n)
        states=json.loads(z.read('batch_status.json'))
        check([s['case_id'] for s in states]==CASES,'Status case/order mismatch')
        for s,r in zip(states,rows):
            check(s['state']==('EXISTING_ANCHOR' if r['case_id']==ANCHOR else 'COMPLETE') and s['stratum']==r['stratum'] and float(s['lesion_volume_cm3'])==float(r['lesion_volume_cm3']),'Status mismatch '+r['case_id'])
        for c,r in new.items():
            prefix=f'cases/{c}/'; pred=z.read(prefix+c+'.nii.gz'); cfg=json.loads(z.read(prefix+'complete.json'))
            config_check(cfg,r,digest(pred))
        for n in names:
            p=stage/'imported'/n; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(z.read(n))
    a=base/'pilot_results/pilot_output_5fold_tta'; r=next(r for r in rows if r['case_id']==ANCHOR)
    p=a/(ANCHOR+'.nii.gz'); cfg=json.loads((a/'inference_config.json').read_text())
    check(sha(p)==ANCHOR_SHA,'Anchor SHA256 mismatch'); config_check(cfg,r,ANCHOR_SHA,True)
    d=stage/'imported/cases'/ANCHOR; d.mkdir(parents=True)
    shutil.copy2(p,d/p.name); shutil.copy2(a/'inference_config.json',d/'complete.json')
    check(sha(d/p.name)==ANCHOR_SHA,'Anchor copy mismatch')

def labels(im,allowed=None):
    x=im.get_fdata(dtype=np.float32)
    check(np.isfinite(x).all() and (x>=0).all() and (x<=65535).all() and np.equal(x,np.rint(x)).all(),'Noninteger/invalid label data')
    x=x.astype(np.uint16)
    if allowed is not None: check(np.isin(x,allowed).all(),'Unknown label')
    return x

def same_grid(m,s):
    check(m.shape==s.shape==(240,240,155),'Unexpected grid shape')
    check(np.isfinite(m.affine).all() and np.isfinite(s.affine).all() and np.allclose(m.affine,s.affine,atol=1e-4,rtol=0),'Affine mismatch; no resampling')
    check(nib.aff2axcodes(m.affine)==('L','P','S'),'Unexpected orientation')
    check(np.allclose(m.affine[:3,:3].T@m.affine[:3,:3],np.eye(3),atol=1e-4,rtol=0),'Unexpected voxel geometry')

def centroid(m,aff): return nib.affines.apply_affine(aff,ndi.center_of_mass(m)).tolist() if m.any() else None

def stats(m,aff,vox):
    n=int(m.sum()); lab,ncc=ndi.label(m,structure=S6); sizes=np.bincount(lab.ravel())[1:]
    return {'voxels':n,'volume_cm3':n*vox/1000,'components_6':int(ncc),'largest_component_fraction':float(sizes.max()/n) if n else None,'centroid_RAS_mm':centroid(m,aff)}

def surface(m,aff): return nib.affines.apply_affine(aff,np.argwhere(m & ~ndi.binary_erosion(m,structure=S6,border_value=0)))

def prox(t,a,aff,vox):
    nt,na=int(t.sum()),int(a.sum()); ov=t&a; n=int(ov.sum()); dist=q=p=None
    if nt and na:
        if n: q=p=nib.affines.apply_affine(aff,np.argwhere(ov)[0]); dist=0.
        else:
            ta,aa=surface(t,aff),surface(a,aff); ds,idx=cKDTree(aa).query(ta); i=int(ds.argmin()); q=ta[i]; p=aa[idx[i]]; dist=float(ds[i])
    return {'reference_voxels':nt,'structure_voxels':na,'overlap_voxels':n,'overlap_mm3':n*vox,'reference_overlap_pct':100*n/nt if nt else None,'structure_overlap_pct':100*n/na if na else None,'min_voxel_center_distance_mm':dist,'closest_reference_RAS_mm':q.tolist() if q is not None else None,'closest_structure_RAS_mm':p.tolist() if p is not None else None}

def qc_figure(c,mri,ref,masks,points,out):
    canon=nib.as_closest_canonical(mri); im=canon.get_fdata(dtype=np.float32); inv=np.linalg.inv(canon.affine)
    def reorient(x): return np.asarray(nib.as_closest_canonical(nib.Nifti1Image(x.astype(np.uint8),mri.affine)).dataobj)
    overlay=[('Brainstem',reorient(masks['brainstem']),'#00e5ff'),('Cerebellum',reorient(masks['cerebellum']),'#64dd17'),('Fourth ventricle',reorient(masks['fourth_ventricle']),'#ab8cff'),('BraTS all nonzero',reorient(ref),'#ffba3b'),('Model tumor (diagnostic)',reorient(masks['predicted_tumor']),'#ff6e9b')]
    finite=im[np.isfinite(im)&(im>0)]; check(finite.size>0,'MRI empty'); lo,hi=np.percentile(finite,[1,99]); check(hi>lo,'MRI constant')
    points=[(name,p) for name,p in points if p is not None]; fig,axs=plt.subplots(len(points),3,figsize=(12,3.2*len(points)),squeeze=False,facecolor='black')
    for row,(name,p) in enumerate(points):
        ijk=np.clip(np.rint(nib.affines.apply_affine(inv,p)).astype(int),0,np.array(im.shape)-1)
        for axis,plane in enumerate(['Sagittal','Coronal','Axial']):
            ax=axs[row,axis]; j=int(ijk[axis]); sec=lambda a:np.take(a,j,axis=axis).T
            ax.imshow(sec(im),cmap='gray',origin='lower',vmin=lo,vmax=hi)
            for _,a,color in overlay:
                s=sec(a)
                if s.any() and not s.all(): ax.contour(s.astype(float),levels=[.5],colors=[color],linewidths=.8,origin='lower')
            ax.set_title(f'{name} | {plane} {j}',color='white',fontsize=9); ax.axis('off')
    fig.suptitle(c+' | anatomical review pending | RAS display',color='white'); fig.legend(handles=[Line2D([0],[0],color=color,label=name) for name,_,color in overlay],loc='lower center',ncol=3,fontsize=8); fig.tight_layout(rect=[0,.035,1,.97]); fig.savefig(out,dpi=145,facecolor='black'); plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,required=True); ap.add_argument('--zip',type=Path,required=True); ap.add_argument('--out',type=Path); a=ap.parse_args()
    root=a.root.resolve(); base=root/'derived/brainstem_model/phase2e1_tumorsynth'; manifest=base/'pilot_12_selection_v1_0/pilot_12_manifest.csv'; rows=read_csv(manifest)
    check([r['case_id'] for r in rows]==CASES,'Local pilot manifest mismatch')
    out=a.out or base/'phase2e2_local_audit_v1_0'; check(not out.exists(),'Output already exists; preserve it or specify --out')
    out.parent.mkdir(parents=True,exist_ok=True); stage=Path(tempfile.mkdtemp(prefix='phase2e2_staging_',dir=out.parent)); print('Staging:',stage,flush=True)
    try:
        unpack(a.zip,base,stage,rows); print('=== 12 PREDICTION HASHES AND PROTOCOL: PASS ===',flush=True)
        data=root/'data/brats/raw/extracted/training/BraTS-MEN-Train'; figures=stage/'QC_figures'; figures.mkdir(); masksdir=stage/'masks'; masksdir.mkdir()
        measurements=[]; proximities=[]; diagnostic=[]; review=[]; provenance=[]
        for r in rows:
            c=r['case_id']; src=data/c; mp=src/(c+'-t1c.nii.gz'); rp=src/(c+'-seg.nii.gz'); d=stage/'imported/cases'/c; pp=d/(c+'.nii.gz'); cfg=json.loads((d/'complete.json').read_text())
            mh,rh,ph=sha(mp),sha(rp),sha(pp); check(mh==r['t1c_sha256'] and rh==r['brats_seg_sha256'],'Original MRI/reference hash mismatch '+c); config_check(cfg,r,ph,c==ANCHOR)
            mri,ri,pi=map(nib.load,(mp,rp,pp)); same_grid(mri,ri); same_grid(mri,pi); aff=mri.affine; vox=float(abs(np.linalg.det(aff[:3,:3]))); ref=labels(ri); pred=labels(pi,np.arange(19)); check((ref>0).any(),'Empty reference '+c)
            masks={n:np.isin(pred,ls) for n,ls in STRUCT.items()}; check(masks['brainstem'].any() and masks['cerebellum'].any(),'Empty primary structure '+c)
            st={n:stats(m,aff,vox) for n,m in masks.items()}; ident={'case_id':c,'stratum':r['stratum'],'lesion_id':r['lesion_id'],'locked_lesion_volume_cm3':float(r['lesion_volume_cm3'])}
            for n,v in st.items():
                if c!=ANCHOR:
                    old=cfg['qc']['structures'][n]; check(v['voxels']==old['voxels'] and v['components_6']==old['components_6'],'Independent count mismatch '+c+' '+n)
                    check(np.isclose(v['volume_cm3'],old['volume_cm3'],atol=1e-6,rtol=0),'Volume mismatch '+c+' '+n)
                measurements.append({**ident,'structure':n,**v})
                if n!='predicted_tumor':
                    h=mri.header.copy(); h.set_data_dtype(np.uint8); h.set_slope_inter(1,0); nib.save(nib.Nifti1Image(masks[n].astype(np.uint8),aff,h),masksdir/f'{c}_{n}.nii.gz')
            whole=ref>0; prs={}
            for rn,t in [('all_nonzero',whole)]+[(f'label_{int(k)}',ref==k) for k in np.unique(ref) if k]:
                for n in ['brainstem','cerebellum','fourth_ventricle']:
                    p=prox(t,masks[n],aff,vox); proximities.append({**ident,'reference':rn,'structure':n,**p});
                    if rn=='all_nonzero': prs[n]=p
            mt=masks['predicted_tumor']; nr,nt=int(whole.sum()),int(mt.sum()); overlap=int((mt&whole).sum()); dice=2*overlap/(nr+nt)
            flags=[]
            if not nt: flags.append('MODEL_TUMOR_EMPTY')
            if dice<.5: flags.append('MODEL_TUMOR_DICE_LT_0.5')
            if any(st[n]['components_6']!=1 for n in ('brainstem','cerebellum')): flags.append('PRIMARY_STRUCTURE_MULTICOMPONENT')
            if not st['fourth_ventricle']['voxels']: flags.append('FOURTH_VENTRICLE_EMPTY')
            if any(prs[n]['overlap_voxels']>0 for n in ('brainstem','cerebellum')): flags.append('PRIMARY_STRUCTURE_REFERENCE_OVERLAP')
            diagnostic.append({**ident,'whole_reference_volume_cm3':nr*vox/1000,'model_tumor_volume_cm3':nt*vox/1000,'overlap_mm3':overlap*vox,'dice_model_vs_all_nonzero':dice,'reference_label_counts':json.dumps({str(int(k)):int((ref==k).sum()) for k in np.unique(ref) if k}),'flags':';'.join(flags)})
            pts=[('Brainstem centroid',st['brainstem']['centroid_RAS_mm']),('Cerebellum centroid',st['cerebellum']['centroid_RAS_mm']),('BraTS centroid',centroid(whole,aff)),('Nearest brainstem interface',prs['brainstem']['closest_reference_RAS_mm']),('Nearest cerebellar interface',prs['cerebellum']['closest_reference_RAS_mm']),('Model tumor centroid',st['predicted_tumor']['centroid_RAS_mm'])]
            fig=f'{c}_QC.png'; qc_figure(c,mri,whole,masks,pts,figures/fig)
            review.append({**ident,'review_priority':'PRIORITY' if flags else 'STANDARD','flags':';'.join(flags),'qc_figure':f'QC_figures/{fig}','brainstem_qc':'PENDING','cerebellum_qc':'PENDING','fourth_ventricle_qc':'PENDING','reviewer':'','notes':''})
            provenance.append({**ident,'input_sha256':mh,'brats_seg_sha256':rh,'prediction_sha256':ph,'runtime_seconds':cfg['runtime_seconds'],'spatial_integrity':'PASS','orientation':'LPS','voxel_mm3':vox,'shape':list(mri.shape),'affine':aff.tolist()})
            print(f"PASS {c} | BS {st['brainstem']['volume_cm3']:.3f} cm3 | CB {st['cerebellum']['volume_cm3']:.3f} cm3 | flags: {','.join(flags) or 'none'}",flush=True)
        table(stage/'structure_measurements.csv',measurements); table(stage/'reference_proximity.csv',proximities); table(stage/'model_tumor_diagnostic.csv',diagnostic); table(stage/'manual_qc_queue.csv',review); table(stage/'case_provenance.csv',provenance)
        js(stage/'audit_summary.json',{'cases':12,'spatial_integrity_pass':12,'manual_anatomical_qc':'PENDING','new_inferences':11,'anchor':ANCHOR,'archive_sha256':sha(a.zip),'manifest_sha256':sha(manifest),'model_sha256':MODEL,'nnunet_commit':COMMIT,'reference_definition':'Whole-case original BraTS all nonzero and individual numerical labels; not locked lesion-specific tumor core. Model tumor only diagnostic, not ground truth for anatomy.','distance_definition':'Minimum physical distance between voxel centers; 0 for overlap; disjoint adjacent centers may be 1 mm.','priority_flags':'Descriptive triage only; not automatic rejection. Dice <0.5 chosen for review, not validated threshold.','anatomical_ground_truth_available':False,'atlas_comparison_performed':False,'cases_data':provenance})
        shutil.copy2(a.zip,stage/'imported'/a.zip.name); stage.rename(out)
    except Exception:
        print('AUDIT INCOMPLETE; original files unchanged. Staging preserved:',stage,file=sys.stderr); raise
    print('\n=== PHASE 2E.2 COMPUTATIONAL AUDIT COMPLETE ==='); print('12/12 computational checks PASS; manual anatomical QC PENDING'); print('Output:',out)

if __name__=='__main__': main()
