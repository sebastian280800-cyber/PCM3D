#!/usr/bin/env python3
"""Focused review of 3 label-3 overlaps and possible caudal undercoverage.
Read-only source files; output figures are preliminary, not manual QC decisions.
"""
raise RuntimeError("Private pilot identifiers were replaced. Restore the verified original outside Git before execution.")
import argparse, csv, hashlib
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CASES=['BraTS-MEN-'+x+'-000' for x in ('LOCAL_04','LOCAL_05','LOCAL_07','LOCAL_10')]
COLORS={'brainstem':'#00e5ff','cerebellum':'#64dd17','fourth_ventricle':'#ab8cff','label_3':'#ffba3b','overlap':'#ff3b30'}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def plot(im, overlays, points, path, title, lo, hi, radius=32):
    fig, ax=plt.subplots(len(points),6,figsize=(17,3.15*len(points)),squeeze=False,facecolor='black')
    for i,(name,pt) in enumerate(points):
        for axis,plane in enumerate(('Sagittal','Coronal','Axial')):
            j=int(pt[axis]); other=[k for k in range(3) if k!=axis]; x,y=(int(pt[k]) for k in other)
            for offset in (0,1):
                a=ax[i,axis*2+offset]; a.imshow(np.take(im,j,axis=axis).T,origin='lower',cmap='gray',vmin=lo,vmax=hi,interpolation='nearest')
                if offset:
                    for key,mask in overlays.items():
                        s=np.take(mask,j,axis=axis).T
                        if s.any() and not s.all():a.contour(s.astype(np.uint8),[.5],colors=[COLORS[key]],linewidths=1.0)
                a.set_xlim(max(0,x-radius),min(im.shape[other[0]]-1,x+radius)); a.set_ylim(max(0,y-radius),min(im.shape[other[1]]-1,y+radius));a.set_aspect('equal');a.axis('off');a.set_title(f'{name} | {plane} {j} | '+('contours' if offset else 'MRI'),fontsize=8,color='white')
    fig.suptitle(title+' | RAS display | preliminary QC',color='white'); fig.legend(handles=[Line2D([0],[0],color=COLORS[k],label=k) for k in overlays],loc='lower center',ncol=len(overlays),fontsize=9);fig.tight_layout(rect=[0,.045,1,.96]);fig.savefig(path,dpi=145,facecolor='black');plt.close(fig)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args()
    base=a.root/'derived/brainstem_model/phase2e1_tumorsynth/phase2e2_local_audit_v1_0'; out=base.parent/'phase2e3_targeted_qc_v1_0';out.mkdir(exist_ok=True)
    with (base/'case_provenance.csv').open() as f: rows={r['case_id']:r for r in csv.DictReader(f)}
    for c in CASES:
        src=a.root/'data/brats/raw/extracted/training/BraTS-MEN-Train'/c
        paths=[src/(c+'-t1c.nii.gz'),src/(c+'-seg.nii.gz'),base/'imported/cases'/c/(c+'.nii.gz')]
        for p,k in zip(paths,('input_sha256','brats_seg_sha256','prediction_sha256')):
            if sha(p)!=rows[c][k]:raise ValueError(f'Hash mismatch: {p}')
        imgs=list(map(nib.load,paths));
        if any(x.shape!=imgs[0].shape or not np.allclose(x.affine,imgs[0].affine,rtol=0,atol=1e-4) for x in imgs[1:]):raise ValueError('Grid mismatch '+c)
        im,ref,pred=[np.asarray(nib.as_closest_canonical(x).dataobj) for x in imgs]
        masks={'brainstem':pred==13,'cerebellum':np.isin(pred,[5,6]),'fourth_ventricle':pred==12,'label_3':ref==3}
        valid=im[np.isfinite(im)&(im>0)];lo,hi=np.percentile(valid,[1,99]);
        if c.endswith('LOCAL_10-000'):
            bs=np.argwhere(masks['brainstem']);mid=np.rint(np.median(bs,axis=0)).astype(int);bottom=int(bs[:,2].min());top=int(bs[:,2].max()); pts=[]
            for offset in (-10,-5,0,5,10):
                p=mid.copy();p[2]=np.clip(bottom+offset,0,im.shape[2]-1);pts.append((f'Caudal edge {offset:+} mm',p))
            plot(im,masks,pts,out/f'{c}_caudal.png',c+f' | brainstem z range {bottom}–{top}',lo,hi,radius=42)
            print(c,'brainstem RAS display z min/max:',bottom,top,flush=True)
        else:
            for structure in ('brainstem','cerebellum'):
                ov=masks[structure]&masks['label_3']; labs,n=ndi.label(ov,structure=ndi.generate_binary_structure(3,1)); counts=np.bincount(labs.ravel());counts[0]=0
                if not n:raise ValueError('Expected overlap absent '+c+' '+structure)
                # Select an actual overlapping voxel in the largest component nearest its centroid.
                vox=np.argwhere(labs==counts.argmax());p=vox[np.argmin(np.sum((vox-vox.mean(axis=0))**2,axis=1))];pts=[]
                for offset in (-2,0,2):
                    q=np.clip(p+offset,0,np.array(im.shape)-1);pts.append((f'Anchor offset {offset:+}',q))
                plot(im,{**masks,'overlap':ov},pts,out/f'{c}_{structure}_overlap.png',c+f' | {structure} / label 3 | {int(ov.sum())} voxels | largest cluster {len(vox)}',lo,hi)
                print(c,structure,'overlap voxels:',int(ov.sum()),'components:',n,flush=True)
        del im,ref,pred,masks,imgs
    print('=== TARGETED QC FIGURES COMPLETE ===');print(out)
if __name__=='__main__':main()
