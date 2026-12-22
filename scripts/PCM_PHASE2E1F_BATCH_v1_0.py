#!/usr/bin/env python3
"""Colab batch inference. CPU/FP32, original five-fold TTA; immutable completed case records.
Requires authorized private Drive storage. No reference tumor masks uploaded.
"""
raise RuntimeError("Private pilot identifiers were replaced. Restore the verified original outside Git before execution.")
import csv, hashlib, json, os, shutil, subprocess, time, zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/content/PCM_TUMORSYNTH')
DRIVE = Path('/content/drive/MyDrive')
SAVE = DRIVE / 'PCM_PHASE2E1F_BATCH'
RECOVERY = DRIVE / 'PCM_PHASE2E1_RECOVERY'
PACKAGE = DRIVE / 'PCM_PHASE2E1F_11_NEW_T1C.zip'
PACKAGE_SHA = 'cd126dffb5290ed4289879dce1d05f88fde87ce4dfaad6b40493c70a21d72018'
MODEL_ZIP = DRIVE / 'TumorSynth_v1.0.zip'
MODEL_SHA = '8948c00667e4b2fa96a23cb18a5bd043c365429033d2f20d6702ec85ed2df7b5'
ANCHOR = 'BraTS-MEN-LOCAL_01-000'
ANCHOR_SHA = 'af7a504acfa4a6581993186e072b8b81a7828016721c7b9e5de658727a5f396a'
ANCHOR_INPUT_SHA = 'b93bf322cc7f8404019c77ca69ef1deff9ecc37dff1e93e1c23039c12295b670'
COMMIT = '7f1e273fa1021dd2ff00df2ada781ee3133096ef'
CASES = ['BraTS-MEN-'+x for x in ['LOCAL_02-000','LOCAL_03-000','LOCAL_04-000','LOCAL_05-000','LOCAL_01-000','LOCAL_06-000','LOCAL_07-000','LOCAL_08-000','LOCAL_09-000','LOCAL_10-000','LOCAL_11-000','LOCAL_12-000']]
PINS = {'numpy':'1.23.5','scipy':'1.10.1','scikit-image':'0.21.0','torch':'2.1.2+cu118','torchvision':'0.16.2+cu118','batchgenerators':'0.25.1','scikit-learn':'1.3.2','pandas':'2.1.4','SimpleITK':'2.3.1','MedPy':'0.4.0','dicom2nifti':'2.4.11','pydicom':'2.4.4','python-gdcm':'3.0.24.1','nibabel':'5.2.1','matplotlib':'3.8.4','tqdm':'4.70.1'}
PYTHON = ROOT / 'env/bin/python'
REPO = ROOT / 'nnUNet'
SOURCE = ROOT / 'weights/TumourSynth_v1.0'
MODEL = SOURCE / 'nnUNetTrainerV2__nnUNetPlansv2.1'
ENV = os.environ.copy()
ENV.pop('PYTHONPATH',None)
ENV.update({'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','CUDA_VISIBLE_DEVICES':'','PYTHONUNBUFFERED':'1','nnUNet_raw_data_base':str(ROOT/'nnUNet_raw_data'),'nnUNet_preprocessed':str(ROOT/'nnUNet_preprocessed'),'RESULTS_FOLDER':str(ROOT/'results')})

def check(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def atomic_json(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.part'); t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); t.replace(p)

def copy_verified(src,dst):
    dst=Path(dst); dst.parent.mkdir(parents=True,exist_ok=True)
    t=dst.with_name(dst.name+'.part'); shutil.copy2(src,t)
    check(sha(src)==sha(t),'Copy checksum mismatch: '+str(dst)); t.replace(dst)

def read_package():
    check(PACKAGE.is_file(),'Upload the pilot ZIP to MyDrive: '+str(PACKAGE))
    check(sha(PACKAGE)==PACKAGE_SHA,'Pilot ZIP SHA256 mismatch')
    with zipfile.ZipFile(PACKAGE) as z:
        expected={'pilot_12_manifest.csv','pilot_12_selection.json'}|{f'images/{c}_0000.nii.gz' for c in CASES if c!=ANCHOR}
        check(len(z.namelist())==len(expected) and set(z.namelist())==expected,'Unexpected ZIP members')
        rows=list(csv.DictReader(z.read('pilot_12_manifest.csv').decode('utf-8-sig').splitlines()))
        check([r['case_id'] for r in rows]==CASES,'Manifest case/order mismatch')
        for r in rows:
            c=r['case_id']; check(r['status']==('EXISTING_ANCHOR' if c==ANCHOR else 'PENDING_INFERENCE'),'Unexpected status')
            if c==ANCHOR: check(r['t1c_sha256']==ANCHOR_INPUT_SHA,'Anchor input mismatch'); continue
            b=z.read(f'images/{c}_0000.nii.gz')
            check(len(b)==int(r['t1c_bytes']) and hashlib.sha256(b).hexdigest()==r['t1c_sha256'],'Input hash mismatch '+c)
        for name in ['pilot_12_manifest.csv','pilot_12_selection.json']:
            p=SAVE/name; t=p.with_name(p.name+'.part'); t.write_bytes(z.read(name)); t.replace(p)
    return rows

def expected_config(row):
    return {'case_id':row['case_id'],'input_sha256':row['t1c_sha256'],'model_sha256':MODEL_SHA,'nnunet_commit':COMMIT,'folds':[0,1,2,3,4],'tta':True,'mixed_precision':False,'device':'cpu','modality':'T1c'}

def anchor_check():
    p=RECOVERY/'pilot_output_5fold_tta'/f'{ANCHOR}.nii.gz'
    check(p.is_file() and sha(p)==ANCHOR_SHA,'Original anchor missing or hash mismatch')
    c=json.loads((p.parent/'inference_config.json').read_text())
    check(all(c.get(k)==v for k,v in expected_config({'case_id':ANCHOR,'t1c_sha256':ANCHOR_INPUT_SHA}).items()),'Anchor configuration mismatch')
    check(c.get('prediction_sha256')==ANCHOR_SHA and c.get('return_code')==0,'Anchor not marked completed')
    return p

def completed(row):
    c=row['case_id']; d=SAVE/'cases'/c; p=d/f'{c}.nii.gz'; m=d/'complete.json'
    if not m.exists(): return False
    cfg=json.loads(m.read_text())
    check(all(cfg.get(k)==v for k,v in expected_config(row).items()),'Completed case configuration mismatch '+c)
    check(p.is_file() and sha(p)==cfg.get('prediction_sha256'),'Completed case file mismatch '+c)
    check(cfg.get('return_code')==0 and cfg.get('qc',{}).get('spatial_integrity')=='PASS','Invalid completion marker '+c)
    return True

def status(rows):
    out=[]
    for r in rows:
        c=r['case_id']; done=c==ANCHOR or completed(r)
        out.append({'case_id':c,'stratum':r['stratum'],'lesion_volume_cm3':r['lesion_volume_cm3'],'state':('EXISTING_ANCHOR' if c==ANCHOR else 'COMPLETE' if done else 'PENDING')})
    atomic_json(SAVE/'batch_status.json',out)
    print('\n=== PILOT STATUS ===',flush=True)
    for r in out: print(r['case_id'],r['state'],flush=True)
    print('Completed:',sum(r['state']!='PENDING' for r in out),'/ 12',flush=True)
    return out

def run(args,log,cwd=None):
    args=[str(a) for a in args]; print('\n>>>', ' '.join(args[:7]),flush=True)
    with Path(log).open('a') as f:
        f.write('\nCOMMAND '+repr(args)+'\n'); f.flush()
        proc=subprocess.Popen(args,env=ENV,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in proc.stdout:
            print(line,end='',flush=True); f.write(line); f.flush()
        rc=proc.wait()
    check(rc==0,'Command failed: '+str(rc)+'; log: '+str(log))

def ensure_env(session):
    log=session/'installation.log'; ROOT.mkdir(parents=True,exist_ok=True)
    check(MODEL_ZIP.is_file() and MODEL_ZIP.stat().st_size==2323681606,'Model ZIP missing or wrong size')
    check(sha(MODEL_ZIP)==MODEL_SHA,'Model ZIP hash mismatch')
    # Check extracted files against the original archive CRC and size, not just existence.
    with zipfile.ZipFile(MODEL_ZIP) as z:
        import zlib
        for info in z.infolist():
            name=info.filename
            if not name.startswith('TumourSynth_v1.0/') or info.is_dir() or Path(name).name=='.DS_Store': continue
            check('..' not in Path(name).parts,'Unsafe model archive path')
            p=ROOT/'weights'/name
            good=p.is_file() and p.stat().st_size==info.file_size
            if good:
                crc=0
                with p.open('rb') as f:
                    for b in iter(lambda:f.read(8*1024*1024),b''): crc=zlib.crc32(b,crc)
                good=crc==info.CRC
            if not good:
                p.parent.mkdir(parents=True,exist_ok=True); t=p.with_name(p.name+'.part')
                with z.open(info) as src,t.open('wb') as dst: shutil.copyfileobj(src,dst,8*1024*1024)
                t.replace(p)
    for name in ['plans.pkl','postprocessing.json']+[f'fold_{i}/model_final_checkpoint{s}' for i in range(5) for s in ['.model','.model.pkl']]:
        check((MODEL/name).is_file(),'Missing model file '+name)
    print('MODEL INTEGRITY: PASS',flush=True)
    conda=Path('/content/miniforge/bin/conda')
    if not conda.is_file():
        run(['curl','-fL','--retry','3','https:'+'//github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh','-o','/tmp/miniforge.sh'],log)
        run(['bash','/tmp/miniforge.sh','-b','-p','/content/miniforge'],log)
    if not PYTHON.is_file(): run([conda,'create','-p',ROOT/'env','--override-channels','-c','conda-forge','python=3.9','pip','-y'],log)
    constraints=ROOT/'batch_constraints.txt'; constraints.write_text(''.join(f'{k}=={v.split("+")[0]}\n' for k,v in PINS.items()))
    if not (REPO/'.git').is_dir(): run(['git','clone','https:'+'//github.com/MIC-DKFZ/nnUNet.git',REPO],log)
    run(['git','checkout',COMMIT],log,cwd=REPO)
    check(subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==COMMIT,'Wrong commit')
    check(not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=REPO,text=True).strip(),'Modified nnU-Net tracked source')
    # Reuse only an environment that has all successful direct pins and the installed inference module.
    probe='import importlib.metadata as m,json; p=json.loads('+repr(json.dumps({**PINS,'nnunet':'1.7.0'}))+'); assert all(m.version(k)==v for k,v in p.items()); from nnunet.inference.predict import predict_from_folder'
    for d in [ROOT/'nnUNet_raw_data',ROOT/'nnUNet_preprocessed',ROOT/'results/nnUNet/3d_fullres']: d.mkdir(parents=True,exist_ok=True)
    target=ROOT/'results/nnUNet/3d_fullres/Task002_Tumor'
    if not target.exists() and not target.is_symlink(): target.symlink_to(SOURCE)
    check(target.resolve()==SOURCE.resolve(),'Unexpected model path')
    good=subprocess.run([str(PYTHON),'-c',probe],env=ENV,capture_output=True).returncode==0
    if not good:
        pip=[PYTHON,'-m','pip','install']
        run(pip+['pip==24.3.1','setuptools==69.5.1','wheel==0.45.1'],log)
        run(pip+['torch==2.1.2','torchvision==0.16.2','--index-url','https:'+'//download.pytorch.org/whl/cu118'],log)
        run(pip+['-c',constraints]+[k for k in PINS if k not in ('torch','torchvision','MedPy')]+['requests','tifffile'],log)
        run(pip+['--no-build-isolation','-c',constraints,'MedPy==0.4.0'],log)
        run(pip+['--no-build-isolation','--no-deps','.'],log,cwd=REPO)
    run([PYTHON,'-c',probe],log)
    run([PYTHON,'-m','pip','check'],log)
    run([PYTHON,'-c','import torch; assert not torch.cuda.is_available(); x=torch.ones(128); assert x.sum().item()==128; print("CPU SMOKE TEST: PASS")'],log)
    lock=subprocess.check_output([str(PYTHON),'-m','pip','freeze'],env=ENV,text=True)
    (session/'requirements_lock.txt').write_text(lock); copy_verified(constraints,session/'constraints.txt')
    (session/'nnunet_commit.txt').write_text(COMMIT+'\n')
    print('ENVIRONMENT: PASS',flush=True)

QC_CODE='''import sys,json
import nibabel as nib
import numpy as np
from scipy import ndimage
m=nib.load(sys.argv[1]); s=nib.load(sys.argv[2]); a=s.get_fdata(dtype=np.float32)
assert m.shape==s.shape and len(s.shape)==3 and np.allclose(m.affine,s.affine,atol=1e-4,rtol=0)
assert np.isfinite(a).all() and np.isin(a,np.arange(19)).all()
assert np.isfinite(s.affine).all()
v=float(abs(np.linalg.det(s.affine[:3,:3]))); assert v>0
assert np.allclose(s.header.get_zooms()[:3],[1,1,1],atol=1e-4,rtol=0)
r={'spatial_integrity':'PASS','shape':list(s.shape),'orientation':list(nib.aff2axcodes(s.affine)),'voxel_mm3':v,'structures':{},'manual_anatomical_qc':'PENDING'}
for n,b in [('brainstem',a==13),('cerebellum',np.isin(a,[5,6])),('fourth_ventricle',a==12),('predicted_tumor',a==18)]:
    k=int(b.sum()); assert k>0 or n in ('fourth_ventricle','predicted_tumor'), 'Empty '+n
    lab,ncc=ndimage.label(b,structure=ndimage.generate_binary_structure(3,1)); counts=np.bincount(lab.ravel())[1:]
    r['structures'][n]={'voxels':k,'volume_cm3':k*v/1000,'components_6':int(ncc),'largest_component_fraction':float(counts.max()/k) if k else None,'centroid_RAS_mm':nib.affines.apply_affine(s.affine,ndimage.center_of_mass(b)).tolist() if k else None}
    del lab,counts
print(json.dumps(r,allow_nan=False))
'''

def predict(row,session):
    c=row['case_id']; d=SAVE/'cases'/c; d.mkdir(parents=True,exist_ok=True)
    # Separate attempt paths avoid stale NIfTIs or accidental reuse of a partial output.
    attempt=session.name; work=ROOT/'batch_work'/c/attempt; inp=work/'input'; out=work/'output'
    inp.mkdir(parents=True,exist_ok=True); out.mkdir(parents=True,exist_ok=True)
    m=inp/f'{c}_0000.nii.gz'
    with zipfile.ZipFile(PACKAGE) as z, z.open('images/'+m.name) as f, m.open('wb') as g: shutil.copyfileobj(f,g)
    check(sha(m)==row['t1c_sha256'],'MRI hash mismatch '+c)
    cfg=expected_config(row); cfg['session']=attempt
    cmd=[PYTHON,'-u',ROOT/'env/bin/nnUNet_predict','-i',inp,'-o',out,'-t','Task002_Tumor','-m','3d_fullres','-tr','nnUNetTrainerV2','-p','nnUNetPlansv2.1','-f','0','1','2','3','4','-chk','model_final_checkpoint','--disable_mixed_precision','--all_in_gpu','False','--num_threads_preprocessing','1','--num_threads_nifti_save','1','--overwrite_existing']
    cfg['command']=[str(x) for x in cmd]; atomic_json(d/f'attempt_{attempt}.json',cfg)
    print('\n=== CASE '+c+' ===',flush=True); start=time.monotonic()
    run(cmd,d/f'inference_{attempt}.log')
    p=out/f'{c}.nii.gz'; check(p.is_file(),'Missing prediction')
    # Immediately copy exported NIfTI, then validate; complete.json is the last commit marker.
    dest=d/p.name; copy_verified(p,dest)
    result=subprocess.run([str(PYTHON),'-c',QC_CODE,str(m),str(dest)],env=ENV,text=True,capture_output=True)
    if result.returncode: print(result.stdout,result.stderr,flush=True); raise RuntimeError('QC failed '+c)
    qc=json.loads(result.stdout.strip().splitlines()[-1]); cfg.update({'return_code':0,'runtime_seconds':time.monotonic()-start,'prediction_sha256':sha(dest),'qc':qc})
    atomic_json(d/'complete.json',cfg)
    check(completed(row),'Completion verification failed '+c)
    print('PERSISTENT CASE PASS:',c,flush=True); print(json.dumps(qc,indent=2),flush=True)
    shutil.rmtree(work)

def main(max_cases=3):
    if not DRIVE.is_dir():
        raise RuntimeError('Mount Drive in the Colab notebook kernel before running this script')
    check(1<=max_cases<=11,'max_cases must be 1..11')
    check(DRIVE.is_dir(),'Drive mount unavailable'); SAVE.mkdir(exist_ok=True)
    rows=read_package(); anchor_check(); print('INPUT PACKAGE AND ANCHOR: PASS',flush=True)
    pending=[r for r in rows if r['case_id']!=ANCHOR and not completed(r)]
    status(rows)
    if not pending: print('=== PILOT 12/12 COMPLETE ===',flush=True); return
    session=SAVE/'sessions'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); session.mkdir(parents=True)
    copy_verified(Path(__file__),session/'batch_script.py')
    ensure_env(session)
    for r in pending[:max_cases]:
        predict(r,session); status(rows)
    left=sum(r['case_id']!=ANCHOR and not completed(r) for r in rows)
    print('\n=== BATCH COMPLETE ===',flush=True); print('Remaining:',left,flush=True)
    if left==0: print('=== PILOT 12/12 COMPLETE ===',flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--max-cases',type=int,default=3); main(p.parse_args().max_cases)
