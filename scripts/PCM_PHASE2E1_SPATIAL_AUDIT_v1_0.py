#!/usr/bin/env python3
"""Phase 2E.1e: local pilot audit. No inference, registration or resampling."""
raise RuntimeError("Private pilot identifiers were replaced. Restore the verified original outside Git before execution.")
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CASE = 'BraTS-MEN-LOCAL_01-000'
EXPECTED = {'pilot_output_fold0': '9eeea13d3efce83701d7b67a7317fc3c1da4b7260a82005165236f24a6f11e58',
            'pilot_output_5fold_tta': 'af7a504acfa4a6581993186e072b8b81a7828016721c7b9e5de658727a5f396a'}
MRI_SHA = 'b93bf322cc7f8404019c77ca69ef1deff9ecc37dff1e93e1c23039c12295b670'
PREVIOUS = {'fold0': {'brainstem':16661,'cerebellum':115950,'fourth_ventricle':918,'predicted_tumor':8366},
            'fivefold_tta': {'brainstem':16802,'cerebellum':116889,'fourth_ventricle':940,'predicted_tumor':1856}}
STRUCT = {'brainstem':(13,), 'cerebellum':(5,6),'fourth_ventricle':(12,), 'predicted_tumor':(18,)}
S6 = ndi.generate_binary_structure(3,1)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def locate(base, name):
    paths = sorted(base.rglob(name))
    require(len(paths)==1, f'Expected exactly one {name} in {base}; found {paths}')
    return paths[0]

def same_grid(a,b,name):
    require(len(a.shape)==3 and a.shape==b.shape, f'{name}: shape mismatch {a.shape} vs {b.shape}')
    require(np.allclose(a.affine,b.affine,atol=1e-4,rtol=0),f'{name}: affine mismatch; no automatic resampling')

def read_labels(im, name, allowed=None):
    x=im.get_fdata(dtype=np.float32)
    require(np.isfinite(x).all() and (x>=0).all() and np.equal(x,np.rint(x)).all(),f'{name}: invalid labels')
    require(x.max()<=65535,f'{name}: out-of-range labels')
    x=x.astype(np.uint16)
    if allowed is not None: require(np.isin(x,allowed).all(),f'{name}: unknown labels')
    return x

def points(mask, aff):
    return nib.affines.apply_affine(aff,np.argwhere(mask))

def surfaces(mask,aff):
    return points(mask & ~ndi.binary_erosion(mask,structure=S6,border_value=0),aff)

def compare(a,b,aff,vox):
    na,nb=int(a.sum()),int(b.sum()); inter=int(np.count_nonzero(a&b))
    d={'voxels_fold0':na,'voxels_fivefold_tta':nb,'volume_fold0_cm3':na*vox/1000,
       'volume_fivefold_tta_cm3':nb*vox/1000,'delta_cm3':(nb-na)*vox/1000,
       'delta_pct':100*(nb-na)/na if na else None,
       'dice':2*inter/(na+nb) if na+nb else None,
       'jaccard':inter/(na+nb-inter) if na+nb-inter else None,
       'assd_mm':None,'hd95_mm':None,'centroid_distance_mm':None}
    if na and nb:
        sa,sb=surfaces(a,aff),surfaces(b,aff)
        ab=cKDTree(sb).query(sa)[0]; ba=cKDTree(sa).query(sb)[0]
        d['assd_mm']=float((ab.mean()+ba.mean())/2)
        d['hd95_mm']=float(max(np.percentile(ab,95),np.percentile(ba,95)))
        ca=nib.affines.apply_affine(aff,ndi.center_of_mass(a)); cb=nib.affines.apply_affine(aff,ndi.center_of_mass(b))
        d['centroid_distance_mm']=float(np.linalg.norm(ca-cb))
    return d

def proximity(t,a,aff,vox):
    nt,na=int(t.sum()),int(a.sum()); n=int(np.count_nonzero(t&a))
    d={'reference_voxels':nt,'structure_voxels':na,'overlap_voxels':n,'overlap_mm3':n*vox,
       'reference_overlap_pct':100*n/nt if nt else None,'structure_overlap_pct':100*n/na if na else None,
       'min_voxel_center_distance_mm':None,'closest_reference_RAS_mm':None,'closest_structure_RAS_mm':None}
    if nt and na:
        if n:
            q=points(t&a,aff)[0]; p=q; dist=0.
        else:
            ta,aa=surfaces(t,aff),surfaces(a,aff)
            ds,idx=cKDTree(aa).query(ta); i=int(np.argmin(ds)); q=ta[i]; p=aa[idx[i]]; dist=float(ds[i])
        d.update(min_voxel_center_distance_mm=dist,closest_reference_RAS_mm=q.tolist(),closest_structure_RAS_mm=p.tolist())
    return d

def save_mask(mask,im,path):
    h=im.header.copy(); h.set_data_dtype(np.uint8); h.set_slope_inter(1,0)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8),im.affine,h),path)

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def qc_figure(mri,ref,full,closest,out):
    canon=nib.as_closest_canonical(mri)
    def reorient(x): return np.asarray(nib.as_closest_canonical(nib.Nifti1Image(x.astype(np.uint8),mri.affine)).dataobj)
    im=canon.get_fdata(dtype=np.float32); rr=reorient(ref); ff=reorient(full)
    pos=im[np.isfinite(im)&(im>0)]; lo,hi=np.percentile(pos,[1,99]) if pos.size else np.percentile(im[np.isfinite(im)],[1,99])
    t=np.argwhere(rr>0); center=np.rint(t.mean(0)).astype(int)
    inv=np.linalg.inv(canon.affine)
    point=np.rint(nib.affines.apply_affine(inv,closest)).astype(int)
    point=np.clip(point,0,np.array(im.shape)-1)
    fig,axs=plt.subplots(2,3,figsize=(12,8),facecolor='black')
    for row,ijk in enumerate([center,point]):
        for axis,plane in enumerate(['Sagittal','Coronal','Axial']):
            ax=axs[row,axis]; j=int(ijk[axis]); section=lambda x:np.take(x,j,axis=axis).T
            ax.imshow(section(im),cmap='gray',origin='lower',vmin=lo,vmax=hi)
            for mask,color in [(ff==13,'#00e5ff'),(np.isin(ff,[5,6]),'#64dd17'),(rr>0,'#ffba3b')]:
                s=section(mask)
                if s.any() and not s.all(): ax.contour(s.astype(float),levels=[.5],colors=[color],linewidths=.9,origin='lower')
            ax.set_title(f'{plane} | slice {j}',color='white'); ax.axis('off')
    fig.text(.025,.72,'Reference centroid',color='white',rotation=90,va='center')
    fig.text(.025,.30,'Nearest reference voxel',color='white',rotation=90,va='center')
    fig.suptitle(CASE+' | Five folds + TTA | original BraTS reference',color='white')
    fig.legend(handles=[Line2D([0],[0],color=c,label=l) for c,l in [('#00e5ff','Brainstem'),('#64dd17','Cerebellum'),('#ffba3b','BraTS annotation (all nonzero labels)')]],loc='lower center',ncol=3)
    fig.tight_layout(rect=[.05,.06,1,.94]); fig.savefig(out,dpi=180,facecolor='black'); plt.close(fig)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True); args=ap.parse_args()
    root=args.root; base=root/'derived/brainstem_model/phase2e1_tumorsynth'; pilot=base/'pilot_results'; out=base/'spatial_audit_v1_0'; out.mkdir(parents=True,exist_ok=True)
    data=root/'data/brats/raw/extracted/training/BraTS-MEN-Train'
    mp=locate(data,CASE+'-t1c.nii.gz'); rp=locate(data,CASE+'-seg.nii.gz')
    require(sha(mp)==MRI_SHA,'Original T1c SHA256 differs from inference input; stop and investigate')
    mri=nib.load(mp); refim=nib.load(rp); same_grid(mri,refim,'BraTS reference')
    aff=mri.affine; vox=float(abs(np.linalg.det(aff[:3,:3]))); require(np.isfinite(vox) and vox>0,'Invalid affine')
    ref=read_labels(refim,'BraTS reference'); require((ref>0).any(),'Empty BraTS annotation')
    arrays={}; hashes={'t1c':sha(mp),'brats_seg':sha(rp)}
    for key,folder in [('fold0','pilot_output_fold0'),('fivefold_tta','pilot_output_5fold_tta')]:
        p=pilot/folder/(CASE+'.nii.gz'); require(p.is_file(),f'Missing {p}')
        hashes[key]=sha(p); require(hashes[key]==EXPECTED[folder],f'{key}: prediction SHA256 mismatch')
        config=json.loads((pilot/folder/'inference_config.json').read_text())
        require(config.get('input_sha256')==MRI_SHA and config.get('prediction_sha256')==hashes[key],f'{key}: provenance mismatch')
        require(config.get('folds')==([0] if key=='fold0' else list(range(5))) and config.get('tta')==(key!='fold0'),f'{key}: protocol mismatch')
        im=nib.load(p); same_grid(mri,im,key); arrays[key]=read_labels(im,key,np.arange(19))
    print('=== INPUT HASHES AND SPATIAL GEOMETRY: PASS ===',flush=True)
    print('Shape:',mri.shape,'Orientation:',nib.aff2axcodes(aff),'Voxel mm3:',vox)
    a,b=arrays['fold0'],arrays['fivefold_tta']; rows=[]; counts=[]
    for name,ls in STRUCT.items():
        aa,bb=np.isin(a,ls),np.isin(b,ls)
        if name in ('brainstem','cerebellum'): require(aa.any() and bb.any(),f'Empty {name}')
        rows.append({'structure':name,**compare(aa,bb,aff,vox)})
        for key,mask in [('fold0',aa),('fivefold_tta',bb)]:
            n=int(mask.sum()); cc,ncc=ndi.label(mask,structure=S6); c=np.bincount(cc.ravel())[1:]
            counts.append({'configuration':key,'structure':name,'voxels':n,'prior_reported_voxels':PREVIOUS[key][name],
                'delta_voxels_vs_lost_run':n-PREVIOUS[key][name],'components_6':int(ncc),'largest_component_fraction':float(c.max()/n) if n else None})
            save_mask(mask,mri,out/f'{CASE}_{key}_{name}.nii.gz')
    print('\n=== SPATIAL CONCORDANCE ===')
    for r in rows: print(json.dumps(r))
    print('\n=== REPRODUCIBILITY OF VOXEL COUNTS ===')
    for r in counts: print(json.dumps(r))
    prox=[]; labels=[int(i) for i in np.unique(ref) if i!=0]
    for refname,t in [('all_nonzero',ref>0)]+[(f'label_{i}',ref==i) for i in labels]:
        for key,arr in arrays.items():
            for name in ('brainstem','cerebellum'):
                prox.append({'reference':refname,'configuration':key,'structure':name,**proximity(t,np.isin(arr,STRUCT[name]),aff,vox)})
    print('\n=== BRATS REFERENCE PROXIMITY ===')
    for r in prox: print(json.dumps(r))
    fullrow=next(r for r in prox if r['reference']=='all_nonzero' and r['configuration']=='fivefold_tta' and r['structure']=='brainstem')
    write_csv(out/'spatial_concordance.csv',rows); write_csv(out/'voxel_count_reproducibility.csv',counts); write_csv(out/'reference_proximity.csv',prox)
    report={'case_id':CASE,'hashes':hashes,'input_paths':{'t1c':str(mp),'brats_seg':str(rp)},'shape':list(mri.shape),'affine':aff.tolist(),'voxel_mm3':vox,'reference_label_counts':{str(i):int((ref==i).sum()) for i in labels},'spatial_concordance':rows,'voxel_count_reproducibility':counts,'reference_proximity':prox,'definitions':{'assd':'mean of two directed mean distances between 6-connected boundary voxel centers','hd95':'maximum of two directed 95th percentiles of boundary voxel-center distances','min_distance':'minimum Euclidean voxel-center distance; 0 iff overlapping masks, adjacent disjoint voxels can be 1 mm','reference':'whole case all nonzero labels and separate numerical labels; not locked lesion-specific tumor core'},'manual_qc':'PENDING','anatomical_ground_truth_available':False}
    (out/'spatial_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    qc_figure(mri,ref,b,fullrow['closest_reference_RAS_mm'],out/'reference_interface_QC.png')
    print('\n=== PHASE 2E.1e COMPUTATIONAL AUDIT COMPLETE ===')
    print('Manual anatomical QC: PENDING'); print('Output:',out)

if __name__=='__main__': main()
