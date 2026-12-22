#!/usr/bin/env python3
"""Localize Phase 1B.3 UTSW flags. Read-only atlas QC, no patient or molecular data.
Uses the same LPS physical finite-difference Jacobian as Phase 1B.3.
Run from project root. No registration or automatic acceptance.
"""
import os
os.environ['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS']='1'
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import hashlib,json,shutil,time
import numpy as np
import pandas as pd
import nibabel as nib
import ants
from scipy import ndimage as ndi
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT=Path.cwd()
REG=ROOT/'outputs/PHASE1B/atlas_registration_v1_0'
PREV=ROOT/'outputs/PHASE1B/transform_validation_v1_0'
OUT=ROOT/'outputs/PHASE1B/jacobian_localization_v1_0'
SHAPE=(197,233,189)
AFF=np.eye(4); AFF[:3,3]=[-98,-134,-72]
SRI_SHAPE=(240,240,155)
SRI_AFF=np.eye(4); SRI_AFF[:3,3]=[-239,0,0]
LPS=np.array([-1.,-1.,1.])

def read_retry(fn):
    for k in range(4):
        try: return fn()
        except (OSError,EOFError):
            if k==3: raise
            time.sleep(3*(k+1))

def sha(p):
    def run():
        h=hashlib.sha256()
        with open(p,'rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        return h.hexdigest()
    return read_retry(run)

def scalar(p,shape=SHAPE,aff=AFF):
    def run():
        im=nib.as_closest_canonical(nib.funcs.squeeze_image(nib.load(str(p))))
        d=im.get_fdata(dtype=np.float32)
        if d.shape!=shape or not np.allclose(im.affine,aff,atol=1e-4,rtol=0) or not np.isfinite(d).all():
            raise ValueError(f'Invalid scalar/grid: {p}')
        return d
    return read_retry(run)

def save(p,d):
    im=nib.Nifti1Image(d,AFF); im.set_qform(AFF,1); im.set_sform(AFF,4); im.header.set_xyzt_units('mm'); nib.save(im,str(p))

def points(p,chain,invert):
    q=ants.apply_transforms_to_points(3,pd.DataFrame(p,columns=['x','y','z']),chain,whichtoinvert=invert)
    a=q[['x','y','z']].to_numpy(dtype=float)
    if a.shape!=p.shape or not np.isfinite(a).all(): raise ValueError('Invalid transformed points')
    return a

def stats(a):
    return {k:float(v) for k,v in zip(['min','median','p95','max'],np.percentile(a,[0,50,95,100]))} if len(a) else None

def jacobian(p):
    w=read_retry(lambda:ants.image_read(str(p)))
    u=np.asarray(w.numpy(),dtype=np.float32)
    lps=np.eye(4); lps[:3,:3]=np.asarray(w.direction)@np.diag(w.spacing); lps[:3,3]=w.origin
    if u.shape!=SHAPE+(3,) or not np.isfinite(u).all() or not np.allclose(np.diag([-1.,-1.,1.,1.])@lps,AFF,atol=1e-4,rtol=0): raise ValueError('Invalid forward field or grid')
    inv=np.linalg.inv(lps[:3,:3]).astype(np.float32)
    # Boundary voxels not assessed; NaN deliberately distinguishes them.
    j=np.full(SHAPE,np.nan,dtype=np.float32)
    for start in range(1,SHAPE[0]-1,16):
        end=min(start+16,SHAPE[0]-1)
        b=u[start-1:end+1]
        g=np.stack([np.gradient(b,axis=k,edge_order=1)[1:-1,1:-1,1:-1,:] for k in range(3)],axis=-1)
        m=g@inv
        for k in range(3): m[...,k,k]+=1
        j[start:end,1:-1,1:-1]=np.linalg.det(m)
    if not np.isfinite(j[1:-1,1:-1,1:-1]).all(): raise ValueError('Nonfinite interior Jacobian')
    return j

def main():
    prior=json.loads((PREV/'PHASE1B3_SUMMARY.json').read_text())
    if prior['patients_processed']!=0 or prior['molecular_labels_accessed'] is not False: raise RuntimeError('Unexpected prior state')
    if prior['flags']!=['UTSW: EXTREME_FORWARD_JACOBIAN_IN_ROI']: raise RuntimeError('Unexpected prior flags; review manually')
    if OUT.exists() and any(OUT.iterdir()): raise RuntimeError(f'Output already exists: {OUT}; preserve existing run.')
    if shutil.disk_usage(ROOT).free<2*1024**3: raise RuntimeError('Less than 2 GiB free')
    OUT.mkdir(parents=True,exist_ok=True)
    refs=REG/'references'; folder=REG/'UTSW_to_MNI2009b'
    ch=json.loads((folder/'transform_chain.json').read_text()); fwd=ch['forward_order']; inv=ch['inverse_order']
    if not (len(fwd)==len(inv)==2 and fwd[0].endswith('1Warp.nii.gz') and fwd[1].endswith('.mat') and inv[0]==fwd[1] and inv[1].endswith('1InverseWarp.nii.gz')): raise ValueError('Unexpected transform order')
    for p in set(fwd+inv):
        if sha(p)!=ch['transform_sha256'][p]: raise RuntimeError(f'Transform checksum mismatch: {p}')
    # Verify that the actual reference is still the prior checked artifact.
    records=json.loads((PREV/'PROVENANCE_CHECKS.json').read_text())
    def verified(name):
        r=[x for x in records if Path(x['expected_path']).name==name]
        if len(r)!=1 or not r[0]['matches']: raise RuntimeError(f'Unverified reference: {name}')
        p=Path(r[0]['actual_path'])
        if sha(p)!=r[0]['sha256']: raise RuntimeError(f'Reference hash mismatch: {p}')
        return p
    fixed_path=verified('MNI2009b_asym_T1_1mm_WORKING.nii.gz')
    fixed=scalar(fixed_path)
    roi_raw=scalar(refs/'MNI2009b_brainmask_DERIVED_FROM_EGD_ATLAS.nii.gz')
    # Derived ROI was not among the initial prepared-files checksums: replay it.
    egd_ch=json.loads((REG/'EGD_to_MNI2009b'/'transform_chain.json').read_text())
    ef=egd_ch['forward_order']
    if len(ef)!=2 or not ef[0].endswith('1Warp.nii.gz') or not ef[1].endswith('.mat'): raise ValueError('Unexpected EGD transform order')
    for p in ef:
        if sha(p)!=egd_ch['transform_sha256'][p]: raise RuntimeError(f'EGD transform checksum mismatch: {p}')
    replay_roi=ants.apply_transforms(fixed=ants.image_read(str(fixed_path)),moving=ants.image_read(str(verified('MNI2009a_sym_brainmask.nii.gz'))),transformlist=ef,whichtoinvert=[False,False],interpolator='nearestNeighbor').numpy()
    if not np.array_equal(roi_raw,replay_roi): raise RuntimeError('Derived ROI replay mismatch')
    del replay_roi
    if not np.all(np.isin(roi_raw,[0,1])): raise ValueError('Nonbinary ROI')
    roi=roi_raw>0; eroded=ndi.binary_erosion(roi,iterations=3)
    source=scalar(verified('SRI24_SPGR_RAS_3D.nii.gz'),SRI_SHAPE,SRI_AFF)
    warped=scalar(folder/'warped_T1.nii.gz')
    print('Recomputing UTSW Jacobian (no registration)...',flush=True)
    j=jacobian(fwd[0]); low=eroded&(j<.2); high=eroded&(j>5); extreme=low|high
    old=prior['results']['UTSW']['forward_warp_jacobian']['derived_brain_roi']
    observed=(int(eroded.sum()),int(low.sum()),int(high.sum()),int(np.sum(eroded&(j<=0))))
    expected=tuple(old[k] for k in ['n','below_0_2','above_5','nonpositive'])
    if observed!=expected: raise RuntimeError(f'Flag count mismatch {observed} != {expected}')
    save(OUT/'UTSW_FORWARD_JACOBIAN.nii.gz',j)
    save(OUT/'UTSW_EXTREME_JACOBIAN_ROI.nii.gz',low.astype(np.uint8)+2*high.astype(np.uint8))
    ijk=np.argwhere(extreme); ras=nib.affines.apply_affine(AFF,ijk); p=ras*LPS
    q=points(p,fwd,[False,False]); r=points(q,inv,[True,False]); error=np.linalg.norm(r-p,axis=1)
    source_ras=q*LPS; source_ijk=nib.affines.apply_affine(np.linalg.inv(SRI_AFF),source_ras)
    inside=np.all((source_ijk>=0)&(source_ijk<=np.array(SRI_SHAPE)-1),axis=1)
    # Intensity foreground is a descriptive proxy, not an independent brain mask.
    proxy=source>0.05*np.percentile(source[source>0],99)
    in_proxy=ndi.map_coordinates(proxy.astype(np.uint8),source_ijk.T,order=0,mode='constant',cval=0)>0
    depth=ndi.distance_transform_edt(roi)[tuple(ijk.T)]
    df=pd.DataFrame(np.column_stack([ijk,ras,source_ras,error,depth]),columns=['i','j','k','target_x_RAS','target_y_RAS','target_z_RAS','source_x_RAS','source_y_RAS','source_z_RAS','roundtrip_mm','distance_to_derived_mask_exterior_mm'])
    df['jacobian_nonlinear']=j[tuple(ijk.T)]; df['category']=np.where(df.jacobian_nonlinear<.2,'LOW','HIGH'); df['source_grid_inside']=inside; df['source_foreground_proxy']=in_proxy
    # Full chain determinant for target->source mapping, reported descriptively, not new gate.
    affine_det=float(prior['results']['UTSW']['affine_determinant']); df['jacobian_full_pullback']=df.jacobian_nonlinear*affine_det
    comp_rows=[]; df['component']='';
    for name,mask in [('LOW',low),('HIGH',high)]:
        labs,n=ndi.label(mask,structure=np.ones((3,3,3),dtype=bool)); ids=labs[tuple(ijk.T)]
        for cid in range(1,n+1):
            use=(df.category==name)&(ids==cid); sub=df.loc[use]; xyz=sub[['target_x_RAS','target_y_RAS','target_z_RAS']].to_numpy(); ident=f'{name}_{cid:03d}'
            df.loc[use,'component']=ident
            rep=sub.loc[sub.jacobian_nonlinear.idxmin() if name=='LOW' else sub.jacobian_nonlinear.idxmax()]
            comp_rows.append({'component':ident,'category':name,'voxels':len(sub),'centroid_x_RAS':xyz[:,0].mean(),'centroid_y_RAS':xyz[:,1].mean(),'centroid_z_RAS':xyz[:,2].mean(),'min_jacobian':sub.jacobian_nonlinear.min(),'max_jacobian':sub.jacobian_nonlinear.max(),'max_roundtrip_mm':sub.roundtrip_mm.max(),'min_mask_depth_mm':sub.distance_to_derived_mask_exterior_mm.min(),'outside_source_grid':int((~sub.source_grid_inside).sum()),'outside_source_proxy':int((~sub.source_foreground_proxy).sum()),'rep_i':int(rep.i),'rep_j':int(rep.j),'rep_k':int(rep.k)})
    comps=pd.DataFrame(comp_rows).sort_values(['voxels','component'],ascending=[False,True]); comps.to_csv(OUT/'UTSW_EXTREME_COMPONENTS.csv',index=False); df.to_csv(OUT/'UTSW_EXTREME_VOXELS.csv',index=False)
    # Render each cluster in the three planes at the most extreme voxel, six clusters/page.
    lo,hi=np.percentile(fixed[roi],[1,99]); lo2,hi2=np.percentile(warped[roi],[1,99]);
    fs=np.clip((fixed-lo)/max(hi-lo,1e-6),0,1); ws=np.clip((warped-lo2)/max(hi2-lo2,1e-6),0,1)
    for pg,start in enumerate(range(0,len(comps),6),1):
        sub=comps.iloc[start:start+6]; fig,axs=plt.subplots(len(sub),6,figsize=(16,2.8*len(sub)),squeeze=False,layout='constrained')
        for row,(_,c) in enumerate(sub.iterrows()):
            for ax,k in enumerate([int(c.rep_i),int(c.rep_j),int(c.rep_k)]):
                for col,base in [(ax,fs),(ax+3,ws)]:
                    a=axs[row,col]; a.imshow(np.take(base,k,axis=ax).T,cmap='gray',origin='lower',vmin=0,vmax=1)
                    for mask,color in [(low,'#3388ff'),(high,'#ff6633')]:
                        m=np.take(mask,k,axis=ax).T; a.imshow(np.ma.masked_where(~m,m),cmap=ListedColormap([color]),origin='lower',alpha=.85,vmin=0,vmax=1)
                    a.set_title(f'{c.component} · {int(c.voxels)} vox | {"Fixed" if col<3 else "Warped"}\n{["x","y","z"][ax]}={k+AFF[ax,3]:.0f} mm',fontsize=8); a.axis('off')
        fig.suptitle('UTSW extreme Jacobian localization | blue <0.2; orange >5 | derived ROI, no patient data'); fig.savefig(OUT/f'UTSW_EXTREME_QC_{pg:02d}.png',dpi=125); plt.close(fig)
    report={'decision':'LOCALIZATION COMPLETE — REVIEW REQUIRED','same_roi_counts_as_phase1b3':True,'roi_voxels':observed[0],'low_voxels':observed[1],'high_voxels':observed[2],'nonpositive_voxels':observed[3],'components':len(comps),'largest_component_voxels':int(comps.voxels.max()),'all_flagged_voxel_roundtrip_mm':stats(error),'flagged_roundtrip_p95_exceeds_prior_threshold':bool(np.percentile(error,95)>1),'flagged_roundtrip_max_exceeds_prior_threshold':bool(error.max()>3),'outside_source_grid':int((~inside).sum()),'outside_source_foreground_proxy':int((~in_proxy).sum()),'distance_to_derived_mask_exterior_mm':stats(depth),'independent_anatomical_roi':False,'patients_processed':0,'molecular_labels_accessed':False,'lock_created':False,'pending':['anatomical review of clusters','independent target reference and laterality verification','dTOR grid verification']}
    (OUT/'PHASE1B3C_SUMMARY.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n'); print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__': main()
