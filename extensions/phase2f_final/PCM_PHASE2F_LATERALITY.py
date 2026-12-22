#!/usr/bin/env python3
"""Exploratory laterality analysis; no modification of historical inputs."""
from pathlib import Path
import argparse, json, zipfile
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import affine_transform
from scipy.stats import wilcoxon, binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); a=p.parse_args(); root=a.root.resolve()
out=root/'derived/phase2f_laterality'; out.mkdir(parents=True,exist_ok=True)
def read(s): return pd.read_csv(root/s)
def check(x,msg):
    if not x: raise RuntimeError(msg)
def truth(s):
    v=s.astype(str).str.lower(); check(v.isin(['true','false','1','0']).all(),'Invalid boolean'); return v.isin(['true','1'])
c=read('derived/objective_cohort/phase1c/phase1c_CORRIDOR_MODEL_ELIGIBLE.csv')
r=read('derived/corridor_model/phase2a/phase2a_all_ray_metrics.csv')
v=read('derived/vascular_corridor/phase2c1_corrected/phase2c1_all_ray_artery_metrics.csv')
b=read('derived/corridor_model/phase2b/phase2b_laterality_normalized_rows.csv')
x='centroid_relative_to_pontine_anchor_R_mm'; check(len(c)==156 and c.lesion_id.is_unique and c.case_id.nunique()==155,'Cohort mismatch')
check(np.isfinite(c[x]).all(),'Invalid offsets'); plane=c.centroid_world_R_mm-c[x]; check(np.ptp(plane)<1e-6,'Inconsistent pontine anchor'); plane=float(plane.median())
check(len(r)==9828 and (r.ray_status=='OK').sum()==9789,'Historical ray mismatch')
r=r[truth(r.canonical_ray)&r.ray_status.eq('OK')].copy(); keys=['lesion_id','approach_family','side']; check(not r.duplicated(keys).any(),'Duplicate canonical rays')
families=['ANTERIOR_PETROSAL_KAWASE','POSTERIOR_PETROSAL_RETROLABYRINTHINE','RETROSIGMOID']; expected={('EEA_TRANSCLIVAL','MIDLINE')}|{(f,s) for f in families for s in ['LEFT','RIGHT']}
complete=[k for k,g in r.groupby('lesion_id') if set(zip(g.approach_family,g.side))==expected]; check(len(complete)==152,'Complete cohort mismatch')
c['complete']=c.lesion_id.isin(complete); c['tumor_side']=np.select([c[x]<0,c[x]>0],['LEFT','RIGHT'],default='MIDLINE'); c['near_midline']=c[x].abs()<5
c['subject_proxy']=c.case_id.str.extract(r'^(BraTS-MEN-\d+)-\d+$')[0]; check(c.subject_proxy.notna().all(),'Unexpected case identifiers')
check(not b.duplicated(keys).any(),'Duplicate Phase2B rows'); bb=b.merge(c[['lesion_id',x,'tumor_side']],on='lesion_id',suffixes=('_old','_new')); check(np.allclose(bb[x+'_old'],bb[x+'_new']),'Historical lateral offset mismatch')
check((bb.loc[bb[x+'_new']!=0,'tumor_side_old'].str.upper()==bb.loc[bb[x+'_new']!=0,'tumor_side_new']).all(),'Historical side mismatch')
c[['case_id','lesion_id','subject_proxy',x,'tumor_side','near_midline','complete','core_volume_cm3']].to_csv(out/'cohort_laterality.csv',index=False)
base=c[c.complete & c.tumor_side.ne('MIDLINE')]; sets={'complete':base,'offset_ge5':base[~base.near_midline]}; sets['one_per_subject_proxy']=base.sort_values(['core_volume_cm3','lesion_id'],ascending=[False,True]).drop_duplicates('subject_proxy'); sets['offset_ge5_one_per_subject_proxy']=sets['offset_ge5'].sort_values(['core_volume_cm3','lesion_id'],ascending=[False,True]).drop_duplicates('subject_proxy')
counts=[]
for name,g in {'eligible':c,'canonical_complete':c[c.complete],**sets}.items():
    counts.append(dict(cohort=name,n=len(g),cases=g.case_id.nunique(),subject_proxies=g.subject_proxy.nunique(),left=int(g.tumor_side.eq('LEFT').sum()),right=int(g.tumor_side.eq('RIGHT').sum()),midline=int(g.tumor_side.eq('MIDLINE').sum()),near_midline=int(g.near_midline.sum())))
pd.DataFrame(counts).to_csv(out/'laterality_counts.csv',index=False)
# Reflect in physical RAS coordinates. MNI x=0; SRI pontine anchor proxy, not independently established midsagittal plane.
ch=root/'derived/vascular_corridor/phase2c1_corrected'; sym=[]
for space,folder,suffix,center in [('MNI','source_channels_mni','MNI',0.),('SRI24','registered_channels_sri24','in_SRI24',plane)]:
    for art in ['ICA','VA','PCA','PCoA']:
        imgs=[]
        for side in ['R','L']:
            paths=list((ch/folder).glob(f'*_{side}_{art}_{suffix}.nii.gz')); check(len(paths)==1,f'Channel missing {space} {side} {art}'); imgs.append(nib.load(paths[0]))
        R,L=imgs; check(R.shape==L.shape and len(R.shape)==3 and np.allclose(R.affine,L.affine),'Channel grid mismatch')
        rr=R.get_fdata(dtype=np.float32); ll=L.get_fdata(dtype=np.float32); check(np.isfinite(rr).all() and np.isfinite(ll).all() and min(rr.min(),ll.min())>=-0.025 and max(rr.max(),ll.max())<=1.00001,'Invalid probability')
        # Phase 2F: probability-domain correction in memory
        print('Probability QC:',
              'R_min=', float(rr.min()),
              'L_min=', float(ll.min()),
              'R_negative=', int((rr < 0).sum()),
              'L_negative=', int((ll < 0).sum()))
        np.clip(rr, 0.0, 1.0, out=rr)
        np.clip(ll, 0.0, 1.0, out=ll)
        voxel=abs(np.linalg.det(R.affine[:3,:3])); inv=np.linalg.inv(R.affine)
        for delta in [-2.,0.,2.]:
            F=np.eye(4); F[0,0]=-1; F[0,3]=2*(center+delta); T=inv@F@R.affine
            mirrored=affine_transform(ll,T[:3,:3],T[:3,3],order=1,mode='constant',cval=0,prefilter=False)
            for t in [.05,.10,.20]:
                A=rr>=t; B=ll>=t; C=mirrored>=t; na=int(A.sum()); nb=int(B.sum()); nc=int(C.sum()); inter=int(np.count_nonzero(A&C)); sym.append(dict(space=space,artery=art,threshold=t,plane_R_mm=center+delta,plane_shift_mm=delta,right_mm3=na*voxel,left_mm3=nb*voxel,mirrored_left_mm3=nc*voxel,dice=2*inter/(na+nc) if na+nc else np.nan,volume_asymmetry=(na-nb)/(na+nb) if na+nb else np.nan))
        print('Symmetry',space,art,flush=True)
sym=pd.DataFrame(sym); sym.to_csv(out/'arterial_symmetry.csv',index=False)
z=sym[sym.plane_shift_mm.eq(0)].pivot(index=['artery','threshold'],columns='space',values=['dice','volume_asymmetry']); z.columns=['_'.join(k) for k in z.columns]; z['dice_change']=z.dice_SRI24-z.dice_MNI; z.to_csv(out/'registration_symmetry_effect.csv')
# Canonical artery rows must match the successful geometry keys.
v=v[truth(v.canonical_ray)].copy(); check(not v.duplicated(keys+['artery_key']).any(),'Duplicate vascular rows'); v=v.merge(r[keys],on=keys,validate='many_to_one'); check(len(v[v.lesion_id.isin(complete)])==152*7*9,'Vascular completeness mismatch')
metrics=['intracranial_depth_mm','angular_aperture_p90_deg','normal_brain_intersection_length_mm','cerebellum_intersection_length_mm','brainstem_intersection_length_mm','minimum_brainstem_clearance_mm']; rows=[]; raw=[]
def contrast(g,cohort,family,stratum,metric,artery='',threshold=np.nan,binary=False):
    q=g[['lesion_id','subject_proxy','ipsi','contra']].dropna(); d=q.ipsi-q.contra; n=len(d)
    if not n:return
    if binary:
        pos=int((d>0).sum()); neg=int((d<0).sum()); pv=binomtest(pos,pos+neg).pvalue if pos+neg else 1.; effect=float(d.mean()*100)
    else:
        pv=float(wilcoxon(d).pvalue) if np.any(d!=0) else 1.; effect=float(d.median())
    rows.append(dict(cohort=cohort,family=family,stratum=stratum,metric=metric,artery_role=artery,threshold=threshold,n=n,subject_proxies=q.subject_proxy.nunique(),ipsi_median=q.ipsi.median(),contra_median=q.contra.median(),effect=effect,q1=d.quantile(.25),q3=d.quantile(.75),p=pv,unit='percentage_points' if binary else 'native_units'))
    if cohort=='complete' and stratum=='ALL':
        for rec in q.to_dict('records'):raw.append(dict(rec,family=family,metric=metric,artery_role=artery,threshold=threshold))
for name,g in sets.items():
    for stratum,gg in [('ALL',g),('LEFT',g[g.tumor_side.eq('LEFT')]),('RIGHT',g[g.tumor_side.eq('RIGHT')])]:
        for f in families:
            meta=gg[['lesion_id','subject_proxy','tumor_side']]; h=r[r.approach_family.eq(f)].merge(meta,on='lesion_id'); h['role']=np.where(h.side.eq(h.tumor_side),'ipsi','contra')
            for m in metrics:
                q=h.pivot(index=['lesion_id','subject_proxy'],columns='role',values=m).reindex(columns=['ipsi','contra']).reset_index(); contrast(q,name,f,stratum,m)
            h=v[v.approach_family.eq(f)].merge(meta,on='lesion_id'); h['role']=np.where(h.side.eq(h.tumor_side),'ipsi','contra'); h['artery_role']=np.where(h.artery_key.eq('BA'),'BA',np.where(h.artery_key.str[0].eq(h.side.str[0]),'approach_side_','opposite_side_')+h.artery_key.str[2:]);
            for art,j in h.groupby('artery_role'):
                for t in ['0p05','0p10','0p20']:
                    for m in [f'any_probability_ge_{t}',f'minimum_distance_to_p_ge_{t}_mm']:
                        binary=m.startswith('any_'); j=j.copy(); j[m]=truth(j[m]).astype(int) if binary else pd.to_numeric(j[m]); q=j.pivot(index=['lesion_id','subject_proxy'],columns='role',values=m).reindex(columns=['ipsi','contra']).reset_index(); contrast(q,name,f,stratum,m,art,float(t.replace('p','.')),binary)
res=pd.DataFrame(rows)
def holm(s):
    a=s.to_numpy(); order=np.argsort(a); result=np.empty(len(a)); result[order]=np.minimum(1,np.maximum.accumulate(a[order]*(len(a)-np.arange(len(a))))); return pd.Series(result,index=s.index)
res['p_holm']=res.groupby(['cohort','stratum'])['p'].transform(holm); res.to_csv(out/'paired_corridor_contrasts.csv',index=False); pd.DataFrame(raw).to_csv(out/'paired_lesion_values.csv',index=False)
fig,ax=plt.subplots(figsize=(7,4)); q=sym[(sym.threshold==.10)&(sym.plane_shift_mm==0)].pivot(index='artery',columns='space',values='dice'); q.plot.bar(ax=ax,rot=0); ax.set_ylabel('Mirrored Dice'); ax.set_ylim(0,1); fig.tight_layout(); fig.savefig(out/'Figure_S2_arterial_asymmetry.png',dpi=300); plt.close(fig)
summary=dict(status='PASS_EXPLORATORY',counts=counts,pontine_reference_R_mm=plane,contrasts=len(res),limitations=['SRI24 pontine reference is a proxy, not a validated midsagittal plane','MNI x=0 assumed conventional midline','Registration and resampling effects cannot be separated by this comparison','Subject identifier prefix is a proxy, not verified identity','Lesion-level tests exploratory; one-per-proxy sensitivity','No clinical safety inference'])
(out/'phase2f_summary.json').write_text(json.dumps(summary,indent=2)); package=root/'results/PCM_PHASE2F_FINAL_RESULTS.zip'; package.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(out.iterdir()):
        if f.is_file():z.write(f,f.name)
    z.write(Path(__file__),Path(__file__).name)
print(json.dumps(summary,indent=2)); print('PASS',package)
