import argparse, hashlib, json, importlib.util, gc, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage, stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hash_old(f)
def hash_old(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def module(p):
    s=importlib.util.spec_from_file_location(p.stem,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--original',type=Path,required=True); p.add_argument('--pilot-code',type=Path,required=True); p.add_argument('--package',type=Path,required=True); a=p.parse_args()
    root=a.root.resolve(); base=root/'derived/brainstem_model/phase2e1_tumorsynth'; lock=base/'phase2e6e_final_qc_lock_v1_0/QC_FINAL_LOCKED_465.csv'; raypath=root/'derived/corridor_model/phase2a/phase2a_all_ray_metrics.csv'; out=base/'phase2e7_integral_v1_1'; tmp=out.with_name(out.name+'_working')
    require(not out.exists() and not tmp.exists() and not a.package.exists(),'Output exists; refusing overwrite')
    require(sha(lock)=='dd20cadc60ee81ec724adc861c04d1019b2870ae8358ada440bcc45c0955d2ac','QC hash mismatch'); require(sha(a.original)=='df471db34d8e782cd7e835fb50181422cb15c5c97e769ef40e890ca87067c72f','Original code mismatch')
    o=module(a.original); h=module(a.pilot_code); q=pd.read_csv(lock); r=pd.read_csv(raypath); inp=o.load_inputs(root); c=inp['cohort']; ref,_=h.canonical(inp['reference_t1c']); inv=np.linalg.inv(ref.affine)
    require(len(q)==465 and not q.duplicated(['case_id','structure']).any() and len(c)==156 and c.case_id.nunique()==155 and set(c.case_id)==set(q.case_id),'Cohort mismatch')
    require(len(r)==9828 and (r.ray_status=='OK').sum()==9789 and not r.duplicated(['lesion_id','approach_family','side','azimuth_deg','elevation_deg']).any() and set(r.lesion_id)==set(c.lesion_id),'Historical rays mismatch')
    require((r.groupby('lesion_id').size()==63).all(),'Ray count mismatch')
    _,bs=h.canonical(inp['brainstem_path'],ref); _,labels=h.canonical(inp['label_path'],ref); atlas={'brainstem':bs>0,'cerebellum':labels==181}; del bs,labels
    require(atlas['brainstem'].sum()==30434 and atlas['cerebellum'].sum()==133199,'Atlas volume mismatch')
    ad=ndimage.distance_transform_edt(~atlas['brainstem']).astype(np.float32)
    tmp.mkdir(); anatomy=[]; prox=[]; rays=[]; provenance=[]
    for i,(case, cg) in enumerate(c.groupby('case_id',sort=False),1):
        masks={}; meta={}; md=None
        for z in q[q.case_id==case].itertuples():
            path=root/z.mask_path; require(sha(path)==z.mask_sha256,str(path)); _,arr=h.canonical(path,ref); m=h.binary(arr); require(m.sum()==z.voxels,'Voxel mismatch'); masks[z.structure]=m; meta[z.structure]=dict(final_qc=z.final_qc,strict_include=int(z.strict_include),expanded_include=int(z.expanded_include)); row=dict(case_id=case,structure=z.structure,**meta[z.structure]); anatomy.append(dict(row,**(h.concord(atlas[z.structure],m,ref.affine) if z.structure in atlas else {'mri_volume_cm3':m.sum()/1000})))
        md=ndimage.distance_transform_edt(~masks['brainstem']).astype(np.float32)
        for _,l in cg.iterrows():
            segpath=Path(l.seg_path); _,seg=h.canonical(segpath,ref); cc,comps=h.components(seg); rank=int(l.component_rank_by_core_volume); lesion=cc==comps[rank-1][0]; del seg,cc
            target=ref.affine[:3,:3]@np.argwhere(lesion).mean(axis=0)+ref.affine[:3,3]; rr=r[r.lesion_id==l.lesion_id]; require(np.allclose(rr[['target_world_R_mm','target_world_A_mm','target_world_S_mm']],target,atol=1e-7,rtol=0),'Target mismatch'); require(np.allclose(rr.core_volume_cm3,float(l.core_volume_cm3),atol=1e-9,rtol=0),f'Historical volume metadata mismatch: {l.lesion_id}'); reconstructed_cm3=float(lesion.sum()*abs(np.linalg.det(ref.affine[:3,:3]))/1000); volume_delta=reconstructed_cm3-float(l.core_volume_cm3); print(f'Volume discrepancy {l.lesion_id}: {volume_delta:+.6f} cm3',flush=True) if abs(volume_delta)>.00051 else None
            provenance.append(dict(case_id=case,lesion_id=l.lesion_id,seg_sha256=sha(segpath),voxels=int(lesion.sum()),historical_volume_cm3=float(l.core_volume_cm3),reconstructed_volume_cm3=reconstructed_cm3,volume_delta_cm3=volume_delta))
            for s,m in masks.items():
                d,v=h.proximity(lesion,m,ref.affine); row=dict(case_id=case,lesion_id=l.lesion_id,structure=s,**meta[s],mri_distance_mm=d,mri_overlap_mm3=v)
                if s in atlas:
                    x,y=h.proximity(lesion,atlas[s],ref.affine); row.update(atlas_distance_mm=x,atlas_overlap_mm3=y,delta_distance_mm=d-x,abs_delta_distance_mm=abs(d-x))
                prox.append(row)
            for t in rr.itertuples():
                if t.ray_status!='OK': continue
                entry=np.array([getattr(t,'entry_world_'+k+'_mm') for k in 'RAS']); contact=np.array([getattr(t,'tumor_contact_world_'+k+'_mm') for k in 'RAS']); center=target-entry; end=target+20*center/np.linalg.norm(center); pts,step=o.sample_segment_world(entry,end); hits=np.flatnonzero(o.nearest_mask_values(lesion,pts,inv)[0]); require(len(hits)>0 and np.allclose(pts[hits[0]],contact,atol=1e-6,rtol=0),'Contact mismatch'); pre=pts[:max(1,hits[0])]
                for s,m in masks.items():
                    ml=float(o.nearest_mask_values(m,pre,inv)[0].sum()*step); row=dict(case_id=case,lesion_id=l.lesion_id,structure=s,approach_family=t.approach_family,side=t.side,canonical_ray=t.canonical_ray,azimuth_deg=t.azimuth_deg,elevation_deg=t.elevation_deg,**meta[s],mri_intersection_mm=ml)
                    if s in atlas:
                        al=float(o.nearest_mask_values(atlas[s],pre,inv)[0].sum()*step); require(np.isclose(al,getattr(t,s+'_intersection_length_mm'),atol=1e-6,rtol=0),'Historical intersection mismatch'); row.update(atlas_intersection_mm=al,delta_intersection_mm=ml-al)
                    if s=='brainstem':
                        av=np.nanmin(o.continuous_distance_values(ad,pre,inv)); mv=np.nanmin(o.continuous_distance_values(md,pre,inv)); require(np.isclose(av,t.minimum_brainstem_clearance_mm,atol=1e-5,rtol=0,equal_nan=True),'Historical clearance mismatch'); row.update(atlas_clearance_mm=av,mri_clearance_mm=mv,delta_clearance_mm=mv-av)
                    rays.append(row)
            del lesion
        del masks,md,m,arr; gc.collect(); print(f'{i}/155 {case}',flush=True)
    frames={'anatomical_concordance':pd.DataFrame(anatomy),'lesion_proximity':pd.DataFrame(prox),'same_ray_metrics':pd.DataFrame(rays),'lesion_provenance':pd.DataFrame(provenance)}
    for name,df in frames.items(): df.to_csv(tmp/(name+'.csv'),index=False)
    summaries=[]
    for name in ['anatomical_concordance','lesion_proximity','same_ray_metrics']:
        df=frames[name]; modes=[('all',df)] if name!='same_ray_metrics' else [('canonical',df[o.boolify(df.canonical_ray)]),('all_variants',df)]
        for mode,dd in modes:
            for subset in ['strict','expanded']:
                groups=['structure']+(['approach_family','side'] if name=='same_ray_metrics' else [])
                for key,g in dd[dd[subset+'_include']==1].groupby(groups):
                    for col in g.select_dtypes(include='number'):
                        if col in ['strict_include','expanded_include','azimuth_deg','elevation_deg']: continue
                        v=g[col].dropna();
                        if len(v): summaries.append(dict(dataset=name,mode=mode,subset=subset,group=str(key),metric=col,n=len(v),n_cases=g.loc[v.index,'case_id'].nunique(),median=v.median(),q1=v.quantile(.25),q3=v.quantile(.75),minimum=v.min(),maximum=v.max()))
    pd.DataFrame(summaries).to_csv(tmp/'descriptive_summary.csv',index=False)
    # Exploratory paired case-level tests: collapse repeated lesions/rays within case; no independence claim for repeated subject prefixes.
    tests=[]
    for name,fields in [('lesion_proximity',['delta_distance_mm']),('same_ray_metrics',['delta_intersection_mm','delta_clearance_mm'])]:
        df=frames[name]; df=df[o.boolify(df.canonical_ray)] if name=='same_ray_metrics' else df
        for subset in ['strict','expanded']:
            for key,g in df[df[subset+'_include']==1].groupby(['structure']+(['approach_family','side'] if name=='same_ray_metrics' else [])):
                for field in fields:
                    v=g.groupby('case_id')[field].median().dropna();
                    if len(v): tests.append(dict(dataset=name,subset=subset,group=str(key),metric=field,n_cases=len(v),median_delta=v.median(),p=stats.wilcoxon(v).pvalue if (v!=0).any() else 1.0))
    tt=pd.DataFrame(tests); tt['p_holm']=np.nan
    for _,g in tt.groupby(['dataset','subset']):
        ix=g.p.sort_values().index; tt.loc[ix,'p_holm']=np.minimum(1,np.maximum.accumulate(tt.loc[ix,'p'].to_numpy()*np.arange(len(ix),0,-1)))
    tt.to_csv(tmp/'exploratory_paired_tests.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,4)); d=frames['anatomical_concordance']; ax.boxplot([d[(d.structure==s)&(d.strict_include==1)].dice.dropna() for s in atlas],labels=list(atlas)); ax.set_ylabel('Dice'); fig.tight_layout(); fig.savefig(tmp/'anatomical_dice.png',dpi=300); plt.close(fig)
    (tmp/'audit.json').write_text(json.dumps(dict(status='PASS',n_cases=155,n_lesions=156,n_historical_rays=len(r),n_successful_rays=9789,n_structure_ray_rows=len(rays),qc_sha256=sha(lock),ray_sha256=sha(raypath),original_sha256=sha(a.original),pilot_code_sha256=sha(a.pilot_code),cohort_sha256=sha(inp['phase1c_dir']/'phase1c_CORRIDOR_MODEL_ELIGIBLE.csv'),limitations='Historical volume metadata checked against ray table; reconstructed volume differences recorded, not used as identity gate; centroid, contact and atlas metrics checked. Atlas-based entry fixed; historical first-contact fallback preserved; rejected masks descriptive only; case-level exploratory tests do not establish independent subjects; no clinical validation.',output_hashes={f.name:sha(f) for f in tmp.iterdir()}),indent=2)); tmp.rename(out); shutil.make_archive(str(a.package.with_suffix('')),'zip',out); print('PASS',out,a.package)
if __name__=='__main__': main()
