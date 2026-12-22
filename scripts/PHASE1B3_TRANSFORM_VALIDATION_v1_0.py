#!/usr/bin/env python3
"""Read-only QC of Phase 1B.2 candidates. No patient transforms, no molecular data, no lock.
Run from the project root. Requires the Phase 1B.2 output and original templates.
"""
import os
os.environ['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS']='1'
os.environ['MPLBACKEND']='Agg'
import argparse, hashlib, json, shutil, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import ants
from scipy.ndimage import binary_erosion
import matplotlib.pyplot as plt

SHAPE=(197,233,189)
AFF=np.diag([1.,1.,1.,1.]); AFF[:3,3]=[-98,-134,-72]
SRI_SHAPE=(240,240,155)
SRI_AFF=np.diag([1.,1.,1.,1.]); SRI_AFF[:3,3]=[-239,0,0]
SEED=20261217
# Proposed technical screening thresholds, not anatomical validation criteria.
CUTS={'roundtrip_p95_mm':1.,'roundtrip_max_mm':3.,'replay_nrmse':.01}

def sha(p):
    for i in range(4):
        try:
            h=hashlib.sha256()
            with open(p,'rb') as f:
                for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
            return h.hexdigest()
        except OSError:
            if i==3: raise
            time.sleep(3*(i+1))

def read(p):
    for i in range(4):
        try:
            im=nib.funcs.squeeze_image(nib.load(str(p)))
            im=nib.as_closest_canonical(im)
            d=im.get_fdata(dtype=np.float32)
            if d.ndim!=3 or not np.isfinite(d).all() or not np.any(d):
                raise ValueError(f'Invalid scalar volume {p}')
            return d,im.affine
        except (OSError,EOFError):
            if i==3: raise
            time.sleep(3*(i+1))

def grid(d,a,shape,aff,label):
    if d.shape!=shape or not np.allclose(a,aff,atol=1e-4,rtol=0):
        raise ValueError(f'Unexpected grid {label}: {d.shape}, {a}')

def load_json(p): return json.loads(p.read_text())
def dump(p,obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def stats(x):
    x=np.asarray(x,dtype=float)
    if not x.size or not np.isfinite(x).all(): raise ValueError('Empty or nonfinite statistic')
    return {k:float(v) for k,v in zip(['min','p01','p05','median','p95','p99','max'],np.percentile(x,[0,1,5,50,95,99,100]))}

def recover_sri(src,out):
    # Exact same array, affine, qform/sform, units and storage type as Phase 1B.2.
    d,a=read(src); grid(d,a,SRI_SHAPE,SRI_AFF,'SRI24 original')
    im=nib.Nifti1Image(np.asarray(d,dtype=np.float32),a)
    im.set_qform(a,code=1); im.set_sform(a,code=1); im.header.set_xyzt_units('mm')
    p=out/'recovered_references'/'SRI24_SPGR_RAS_3D.nii.gz'
    p.parent.mkdir(exist_ok=True); nib.save(im,str(p))
    return p

def sample(mask,aff,n,rng):
    idx=np.flatnonzero(mask.ravel())
    if idx.size<n: raise ValueError('Insufficient sampling ROI')
    ijk=np.column_stack(np.unravel_index(rng.choice(idx,n,replace=False),mask.shape))
    ras=nib.affines.apply_affine(aff,ijk)
    return ras*np.array([-1.,-1.,1.])  # ANTs/ITK point coordinates are LPS mm.

def in_grid(lps,shape,aff):
    ras=lps*np.array([-1.,-1.,1.]); ijk=nib.affines.apply_affine(np.linalg.inv(aff),ras)
    return np.all((ijk>=0)&(ijk<=np.asarray(shape)-1),axis=1)

def points(p,chain,invert):
    df=pd.DataFrame(p,columns=['x','y','z'])
    q=ants.apply_transforms_to_points(3,df,chain,whichtoinvert=invert)
    a=q[['x','y','z']].to_numpy(dtype=float)
    if a.shape!=p.shape or not np.isfinite(a).all(): raise ValueError('Invalid transformed points')
    return a

def roundtrip(p,first,first_inv,second,second_inv,other_shape,other_aff):
    q=points(p,first,first_inv); r=points(q,second,second_inv)
    err=np.linalg.norm(r-p,axis=1)
    inside=in_grid(q,other_shape,other_aff)
    return {'n':len(p),'mapped_inside_other_grid':int(inside.sum()),'error_mm':stats(err)},q,r,err

def jacobian(path,roi=None,roi_aff=None):
    # Numerical determinant of I + du/dx in physical LPS coordinates.
    # Work in slabs; exclude the outermost voxel layer from statistics.
    w=ants.image_read(str(path))
    u=np.asarray(w.numpy(),dtype=np.float32)
    if u.ndim!=4 or u.shape[-1]!=3 or not np.isfinite(u).all():
        raise ValueError(f'Invalid displacement field {path}: {u.shape}')
    direction=np.asarray(w.direction,dtype=float)
    spacing=np.asarray(w.spacing,dtype=float)
    lps=np.eye(4); lps[:3,:3]=direction@np.diag(spacing); lps[:3,3]=w.origin
    ras=np.diag([-1.,-1.,1.,1.])@lps
    if roi is not None and (roi.shape!=u.shape[:3] or not np.allclose(roi_aff,ras,atol=1e-4,rtol=0)):
        raise ValueError('Forward displacement field grid does not match fixed ROI')
    inv=np.linalg.inv(lps[:3,:3]).astype(np.float32)
    shape=u.shape[:3]; full=[]; masked=[]
    for start in range(1,shape[0]-1,16):
        end=min(start+16,shape[0]-1)
        b=u[start-1:end+1,:,:,:]
        # g[...,component,index_axis]; physical gradient = g @ inverse(index-to-LPS).
        g=np.stack([np.gradient(b,axis=j,edge_order=1)[1:-1,1:-1,1:-1,:] for j in range(3)],axis=-1)
        m=g@inv
        m[...,0,0]+=1; m[...,1,1]+=1; m[...,2,2]+=1
        det=np.linalg.det(m)
        full.append(det.ravel())
        if roi is not None: masked.append(det[roi[start:end,1:-1,1:-1]])
    def summarize(parts):
        x=np.concatenate(parts)
        return {'n':int(x.size),'nonpositive':int(np.count_nonzero(x<=0)),
                'below_0_2':int(np.count_nonzero(x<.2)), 'above_5':int(np.count_nonzero(x>5)),
                'determinant':stats(x)}
    result={'shape':list(shape),'affine_ras':ras.tolist(),'interior':summarize(full)}
    if masked: result['derived_brain_roi']=summarize(masked)
    return result

def scaled(d):
    x=d[d>0]; lo,hi=np.percentile(x,[1,99]); return np.clip((d-lo)/max(float(hi-lo),1e-6),0,1)

def figure(f,w,out,label):
    f,w=scaled(f),scaled(w)
    cuts=[[68,83,98,113,128],[84,101,118,135,152],[55,73,92,111,129]]
    fig,axs=plt.subplots(3,5,figsize=(15,9),layout='constrained')
    for i,plane in enumerate(['Sagittal','Coronal','Axial']):
        for j,k in enumerate(cuts[i]):
            a=np.take(f,k,axis=i).T; b=np.take(w,k,axis=i).T
            ij=np.indices(a.shape); ck=np.where((ij[0]//16+ij[1]//16)%2==0,a,b)
            axs[i,j].imshow(ck,cmap='gray',origin='lower',vmin=0,vmax=1)
            axs[i,j].set_title(f'{plane} {k+AFF[i,3]:+.0f} mm',fontsize=9); axs[i,j].axis('off')
    fig.suptitle(label+' — extended checkerboard (atlas QC only)')
    fig.savefig(out,dpi=140); plt.close(fig)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default='.')
    ap.add_argument('--registration',default='outputs/PHASE1B/atlas_registration_v1_0')
    ap.add_argument('--outdir',default='outputs/PHASE1B/transform_validation_v1_0')
    args=ap.parse_args(); root=Path(args.root).resolve(); reg=root/args.registration; out=root/args.outdir
    if out.exists() and any(out.iterdir()): raise RuntimeError(f'Output already exists: {out}. Use a new --outdir.')
    out.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(out).free<2*1024**3: raise RuntimeError('Less than 2 GiB free; stop.')
    prov=load_json(reg/'reference_provenance.json'); prior=load_json(reg/'PHASE1B2_SUMMARY.json')
    if prior['patients_processed']!=0 or prior['molecular_labels_accessed'] is not False: raise RuntimeError('Unexpected prior state')
    checks=[]; flags=[]; resolved={}
    print('=== PROVENANCE / SHA256 ===',flush=True)
    for rec in prov['source_files']+prov['prepared_files']:
        p=Path(rec['path']); recovered=False
        if not p.is_file() and p.name=='SRI24_SPGR_RAS_3D.nii.gz':
            src=next(Path(r['path']) for r in prov['source_files'] if Path(r['path']).name=='spgr.nii')
            p=recover_sri(src,out); recovered=True
        if not p.is_file(): raise FileNotFoundError(p)
        observed=sha(p); ok=observed==rec['sha256']
        checks.append({'expected_path':rec['path'],'actual_path':str(p),'sha256':observed,'matches':ok,'recovered':recovered})
        resolved[Path(rec['path']).name]=p
        print(p.name, 'PASS' if ok else 'HASH MISMATCH', '(recovered)' if recovered else '',flush=True)
        if not ok: flags.append('REFERENCE_HASH_MISMATCH:'+str(p))
    dump(out/'PROVENANCE_CHECKS.json',checks)
    if flags:
        dump(out/'PHASE1B3_SUMMARY.json',{'decision':'REVIEW REQUIRED — provenance mismatch','flags':flags,'checks':checks})
        raise RuntimeError('Reference provenance mismatch; stop before mathematical QC')
    refs=reg/'references'
    roi,ra=read(refs/'MNI2009b_brainmask_DERIVED_FROM_EGD_ATLAS.nii.gz'); grid(roi,ra,SHAPE,AFF,'derived ROI')
    if not np.all(np.isin(np.unique(roi),[0,1])): raise ValueError('Derived ROI not binary')
    roi=roi>0; eroded=binary_erosion(roi,iterations=3)
    result={}; rng=np.random.default_rng(SEED)
    for label,source_name,fixed_name,source_shape,source_aff in [
        ('EGD','MNI2009a_sym_T1_RAS.nii.gz','MNI2009b_asym_T1_1mm_WORKING.nii.gz',SHAPE,AFF),
        ('UTSW','SRI24_SPGR_RAS_3D.nii.gz','MNI2009b_asym_T1_1mm_BRAIN_WORKING.nii.gz',SRI_SHAPE,SRI_AFF)]:
        print(f'\n=== {label} ===',flush=True)
        folder=reg/f'{label}_to_MNI2009b'; chain=load_json(folder/'transform_chain.json')
        fwd=chain['forward_order']; inv=chain['inverse_order']
        if not (len(fwd)==len(inv)==2 and fwd[0].endswith('1Warp.nii.gz') and fwd[1].endswith('.mat') and inv[0]==fwd[1] and inv[1].endswith('1InverseWarp.nii.gz')):
            raise ValueError(f'Unexpected transform order: {fwd}, {inv}')
        for p in set(fwd+inv):
            if sha(Path(p))!=chain['transform_sha256'][p]: raise RuntimeError(f'Transform checksum mismatch: {p}')
        affine=ants.read_transform(fwd[1]); par=np.asarray(affine.parameters,dtype=float)
        if par.size!=12 or not np.isfinite(par).all(): raise ValueError('Invalid 3D affine parameters')
        det=float(np.linalg.det(par[:9].reshape(3,3)))
        if det<=0: flags.append(label+': NONPOSITIVE_AFFINE_DETERMINANT')
        moving=resolved[source_name]; fixed=refs/fixed_name
        sd,sa=read(moving); grid(sd,sa,source_shape,source_aff,label+' moving')
        fd,fa=read(fixed); grid(fd,fa,SHAPE,AFF,label+' fixed')
        if label=='EGD':
            sm,sma=read(resolved['MNI2009a_sym_brainmask.nii.gz']); grid(sm,sma,source_shape,source_aff,'EGD source mask'); sm=sm>0
            mask_replay=ants.apply_transforms(fixed=ants.image_read(str(fixed)),moving=ants.image_read(str(resolved['MNI2009a_sym_brainmask.nii.gz'])),transformlist=fwd,whichtoinvert=[False,False],interpolator='nearestNeighbor').numpy()
            if not np.array_equal(mask_replay,roi): flags.append('EGD: DERIVED_MASK_REPLAY_MISMATCH')
            brain,ba=read(refs/'MNI2009b_asym_T1_1mm_BRAIN_WORKING.nii.gz'); grid(brain,ba,SHAPE,AFF,'derived brain target')
            if not np.array_equal(brain,np.where(roi,fd,0)): flags.append('UTSW: BRAIN_TARGET_REPLAY_MISMATCH')
            del mask_replay,brain
        else:
            # SRI24 is skull-stripped; use intensity foreground as a sampling proxy only.
            sm=sd>0.05*np.percentile(sd[sd>0],99)
        sm=binary_erosion(sm,iterations=3)
        print('  Jacobians...',flush=True)
        jf=jacobian(Path(fwd[0]),eroded,AFF); ji=jacobian(Path(inv[1]))
        if jf['derived_brain_roi']['nonpositive']>0: flags.append(label+': NONPOSITIVE_FORWARD_JACOBIAN_IN_ROI')
        if jf['interior']['nonpositive']>0 or ji['interior']['nonpositive']>0: flags.append(label+': NONPOSITIVE_JACOBIAN_IN_FIELD_INTERIOR')
        if jf['derived_brain_roi']['below_0_2'] or jf['derived_brain_roi']['above_5']: flags.append(label+': EXTREME_FORWARD_JACOBIAN_IN_ROI')
        print('  Point inverse consistency...',flush=True)
        p=sample(eroded,AFF,3000,rng); t,q,r,e=roundtrip(p,fwd,[False,False],inv,[True,False],source_shape,source_aff)
        p2=sample(sm,source_aff,3000,rng); s,q2,r2,e2=roundtrip(p2,inv,[True,False],fwd,[False,False],SHAPE,AFF)
        for key,rr in [('target',t),('source',s)]:
            if rr['error_mm']['p95']>CUTS['roundtrip_p95_mm'] or rr['error_mm']['max']>CUTS['roundtrip_max_mm'] or rr['mapped_inside_other_grid']!=rr['n']:
                flags.append(label+': ROUNDTRIP_REVIEW_'+key.upper())
        def point_table(p,q,r,e,direction):
            return pd.DataFrame(np.column_stack([p,q,r,e]),columns=['start_x_lps','start_y_lps','start_z_lps','mapped_x_lps','mapped_y_lps','mapped_z_lps','return_x_lps','return_y_lps','return_z_lps','error_mm']).assign(direction=direction)
        pd.concat([point_table(p,q,r,e,'target-source-target'),point_table(p2,q2,r2,e2,'source-target-source')]).to_csv(out/f'{label}_ROUNDTRIP_POINTS.csv',index=False)
        print('  Replay forward image transform...',flush=True)
        replay=ants.apply_transforms(fixed=ants.image_read(str(fixed)),moving=ants.image_read(str(moving)),transformlist=fwd,whichtoinvert=[False,False],interpolator='linear').numpy()
        stored,wa=read(folder/'warped_T1.nii.gz'); grid(stored,wa,SHAPE,AFF,label+' stored warp')
        if replay.shape!=stored.shape or not np.isfinite(replay).all(): raise ValueError('Invalid replay')
        x=stored[eroded]; y=replay[eroded]; scale=float(np.percentile(x,99)-np.percentile(x,1))
        if scale<=0: raise ValueError('Invalid replay intensity range')
        nrmse=float(np.sqrt(np.mean((x-y)**2,dtype=np.float64))/scale)
        if nrmse>CUTS['replay_nrmse']: flags.append(label+': WARP_REPLAY_MISMATCH')
        figure(fd,stored,out/f'{label}_EXTENDED_QC.png',label)
        result[label]={'affine_determinant':det,'forward_warp_jacobian':jf,'inverse_warp_jacobian':ji,'target_roundtrip':t,'source_roundtrip':s,'replay_nrmse':nrmse,'source_roi':'official 2009a brain mask' if label=='EGD' else 'SRI24 positive intensity proxy','target_roi':'EGD-derived mask, eroded 3 voxels; not independent'}
        print(f'  Affine det={det:.6f}; forward ROI nonpositive={jf["derived_brain_roi"]["nonpositive"]}; inverse interior nonpositive={ji["interior"]["nonpositive"]}',flush=True)
        print(f'  Roundtrip p95: target={t["error_mm"]["p95"]:.4f} mm; source={s["error_mm"]["p95"]:.4f} mm; replay NRMSE={nrmse:.6f}',flush=True)
        del sd,fd,stored,replay,sm
    decision='QUANTITATIVE SCREEN PASS — FINAL ANATOMICAL/DTOR QC PENDING' if not flags else 'REVIEW REQUIRED'
    report={'version':'1.0','decision':decision,'screen_thresholds':CUTS,'seed':SEED,'results':result,'flags':flags,'patients_processed':0,'molecular_labels_accessed':False,'lock_created':False,'pending':['extended visual review','independent target brain/anatomical reference and laterality validation','dTOR grid/index verification']}
    dump(out/'PHASE1B3_SUMMARY.json',report)
    print('\n=== PHASE 1B.3 QUANTITATIVE SCREEN COMPLETE ===',flush=True)
    print('Flags:',flags,flush=True); print('DECISION:',decision,flush=True); print('Summary:',out/'PHASE1B3_SUMMARY.json',flush=True)
    return 0 if not flags else 10
if __name__=='__main__': sys.exit(main())
