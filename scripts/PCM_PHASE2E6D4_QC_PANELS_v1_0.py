import argparse, csv, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import ndimage

p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--package',type=Path,required=True); args=p.parse_args()
root=args.root; base=root/'derived/brainstem_model/phase2e1_tumorsynth'; src=base/'phase2e6d_qc_v1_0'; out=src/'panels_v1_0'; out.mkdir(parents=True,exist_ok=True)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
s=json.loads((src/'interface_screening_summary.json').read_text())
for name,h in s['output_sha256'].items(): assert sha(src/name)==h,name
rows=list(csv.DictReader((src/'manual_qc_queue_429.csv').open())); assert len(rows)==429
cases=sorted({r['case_id'] for r in rows}); assert len(cases)==143
structures=['brainstem','cerebellum','fourth_ventricle']; colors=['#00e5ff','#7fff00','#ffbf00']; raw=root/'data/brats/raw/extracted/training/BraTS-MEN-Train'
inv={r['case_id']:r for r in csv.DictReader((base/'phase2e6c_anatomical_masks_v1_0/prediction_inventory.csv').open())}

def load(p): return nib.as_closest_canonical(nib.load(str(p)))
def slice2(a,axis,k): return np.take(a,k,axis=axis).T

def panel(case, rr, focused=False):
    mp=raw/case/f'{case}-t1c.nii.gz'; sp=raw/case/f'{case}-seg.nii.gz'
    assert sha(mp)==inv[case]['t1c_sha256']; assert all(sha(sp)==r['brats_seg_sha256'] for r in rr)
    im=load(mp); seg=load(sp); a=im.get_fdata(dtype=np.float32); t=np.asanyarray(seg.dataobj); assert im.shape==seg.shape and np.allclose(im.affine,seg.affine,atol=1e-5,rtol=0)
    masks=[]
    for r in rr:
        path=root/r['mask_path']; assert sha(path)==r['mask_sha256']; m=load(path); assert m.shape==im.shape and np.allclose(m.affine,im.affine,atol=1e-5,rtol=0); masks.append(np.asanyarray(m.dataobj)>0)
    union=np.logical_or.reduce(masks); coords=np.where(union); bounds=[(max(0,int(c.min())-15),min(a.shape[i],int(c.max())+16)) for i,c in enumerate(coords)]
    vals=a[np.isfinite(a)&(a>0)]; lo,hi=np.percentile(vals,[1,99]); del vals
    fig,axs=plt.subplots(3,5,figsize=(15,10),facecolor='black')
    for axis in range(3):
        target=union
        if focused:
            target=np.logical_or.reduce([m for m,r in zip(masks,rr) if r['review_priority']=='PRIORITY'])
        profile=target.sum(axis=tuple(i for i in range(3) if i!=axis)); occupied=np.flatnonzero(profile); cum=np.cumsum(profile)/profile.sum()
        indices=[int(occupied[0]),int(np.searchsorted(cum,.25)),int(np.searchsorted(cum,.5)),int(np.searchsorted(cum,.75)),int(occupied[-1])]
        if focused:
            overlap=(target&(t==3)).sum(axis=tuple(i for i in range(3) if i!=axis));
            if overlap.max()>0: indices[2]=int(overlap.argmax())
            else:
                for m,r in zip(masks,rr):
                    if int(r['components_18'])>1:
                        lab,n=ndimage.label(m,structure=ndimage.generate_binary_structure(3,2)); counts=np.bincount(lab.ravel()); counts[0]=0; small=m&(lab!=counts.argmax()); pr=small.sum(axis=tuple(i for i in range(3) if i!=axis));
                        if pr.max()>0: indices[2]=int(pr.argmax()); break
            indices.sort()
        dims=[i for i in range(3) if i!=axis]
        for j,k in enumerate(indices):
            ax=axs[axis,j]; ax.imshow(slice2(a,axis,k),cmap='gray',origin='lower',vmin=lo,vmax=hi,interpolation='nearest')
            for m,c in zip(masks,colors):
                b=slice2(m,axis,k)
                if b.any() and not b.all(): ax.contour(b,levels=[.5],colors=[c],linewidths=.65)
            for label,c in [(t==3,'#ff4545'),(t>0,'#ff80ff')]:
                b=slice2(label,axis,k)
                if b.any() and not b.all(): ax.contour(b,levels=[.5],colors=[c],linewidths=.55)
            ax.set_xlim(*bounds[dims[0]]); ax.set_ylim(*bounds[dims[1]]); ax.set_title(f'{["Sagittal","Coronal","Axial"][axis]} | RAS index {k}',color='white',fontsize=9); ax.axis('off')
    fig.suptitle(case+' | '+('TARGETED' if focused else 'SYSTEMATIC')+' | canonical RAS display only',color='white',fontsize=14)
    fig.legend([Line2D([0],[0],color=c) for c in colors+['#ff4545','#ff80ff']],structures+['BraTS label 3','BraTS all tumor'],loc='lower center',ncol=5,labelcolor='white',facecolor='black',fontsize=10)
    fig.subplots_adjust(left=.02,right=.98,top=.93,bottom=.07,wspace=.03,hspace=.13)
    dest=out/(case+('_targeted.jpg' if focused else '_systematic.jpg')); fig.savefig(dest,dpi=120,facecolor='black',pil_kwargs={'quality':90}); plt.close(fig); return dest

files=[]
for i,c in enumerate(cases,1):
    rr=sorted([r for r in rows if r['case_id']==c],key=lambda r:structures.index(r['structure'])); assert [r['structure'] for r in rr]==structures
    files.append(panel(c,rr))
    if any(r['review_priority']=='PRIORITY' for r in rr): files.append(panel(c,rr,True))
    print(f'[{i}/143] {c}',flush=True)
assert len(files)==203
manifest=out/'panel_manifest.csv'
with manifest.open('w') as f:
    w=csv.writer(f); w.writerow(['filename','sha256']); w.writerows((p.name,sha(p)) for p in files)
args.package.parent.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(args.package,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in files+[manifest,src/'manual_qc_queue_429.csv']: z.write(f,f.name)
with zipfile.ZipFile(args.package) as z: assert z.testzip() is None
print('SYSTEMATIC: 143 | TARGETED: 60 | TOTAL: 203'); print('PACKAGE:',args.package); print('SHA256:',sha(args.package)); print('PANEL GENERATION PASS; ANATOMICAL QC PENDING')
