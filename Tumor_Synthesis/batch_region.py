import os, sys, json
import numpy as np, torch, SimpleITK as sitk, nibabel as nib
os.environ['PATH'] = (r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';' + os.environ.get('PATH', ''))
sys.path.insert(0, '.')
import gen_region_v2 as G

ct = sitk.ReadImage('G:/JHU_CA/nifti/PANCREAS_0001.nii.gz')
lbl = sitk.ReadImage('G:/JHU_CA/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz')
img = sitk.GetArrayFromImage(ct).astype(np.float32)
mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]
org = np.where(np.isin(mask, [1,2]))
z0,z1 = np.min(org[0]),np.max(org[0]); y0,y1 = np.min(org[1]),np.max(org[1]); x0,x1 = np.min(org[2]),np.max(org[2])
crop_mask = mask[z0:z1+1, y0:y1+1, x0:x1+1]
sel = np.isin(crop_mask, [1,2])
from sklearn.decomposition import PCA
pan = np.argwhere(sel); v = PCA(n_components=3).fit(pan).components_[0]
proj = pan @ v
head_pool = pan[proj > np.percentile(proj, 80)]
tail_pool = pan[proj < np.percentile(proj, 20)]

OUT = 'D:/code/JHU_CA/output_region_v2'
AFFINE = np.eye(4); AFFINE[0,0]=AFFINE[1,1]=0.859; AFFINE[2,2]=1.0
results = []
for seed in [42, 7, 123, 2024, 777]:
    for steps in [60, 80, 100]:
        rng = np.random.default_rng(seed)
        pool = head_pool if rng.random() < 0.6 else tail_pool
        sp = pool[int(rng.integers(0, len(pool)))]
        r = G.run_region_pipeline(img, mask, steps=steps, seed=seed, seed_override=sp)
        d = os.path.join(OUT, f'region_S{steps}_seed{seed}')
        os.makedirs(d, exist_ok=True)
        nib.save(nib.Nifti1Image(r['state'].astype(np.int16), AFFINE), os.path.join(d, 'state.nii.gz'))
        nib.save(nib.Nifti1Image(r['ct_full'].astype(np.float32), AFFINE), os.path.join(d, 'ct.nii.gz'))
        nib.save(nib.Nifti1Image(r['ct_full_orig'].astype(np.float32), AFFINE), os.path.join(d, 'ct_original.nii.gz'))
        nib.save(nib.Nifti1Image(r['mask'].astype(np.uint8), AFFINE), os.path.join(d, 'mask.nii.gz'))
        nib.save(nib.Nifti1Image(r['labels'].astype(np.uint8), AFFINE), os.path.join(d, 'labels.nii.gz'))
        nib.save(nib.Nifti1Image(r['A'].astype(np.float32), AFFINE), os.path.join(d, 'A.nii.gz'))
        t = int(((r['state']>=10)&(r['state']<160)).sum()); nec = int((r['state']==-1).sum())
        atr = int((r['labels']==3).sum()); dd = int((r['labels']==4).sum())
        results.append(dict(seed=seed, steps=steps, tumor=t, nec=nec, atrophy=atr,
                            duct_dilated=dd, death=r['death_flag'],
                            dhu_atr=round(r['hu_changes'].get('atrophy',0),1)))
        print(f"seed={seed} S{steps}: tumor={t} nec={nec} atr={atr} duct={dd} death={r['death_flag']}", flush=True)
with open(os.path.join(OUT, 'region_batch.json'), 'w') as f:
    json.dump(results, f, indent=1)
print(f"done {len(results)}", flush=True)
