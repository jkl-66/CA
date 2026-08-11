import os
import numpy as np, nibabel as nib
import compare_morphology as CM
MSD = 'G:/JHU_CA/Task07_Pancreas/Task07_Pancreas'
imgs = sorted([f for f in os.listdir(os.path.join(MSD,'imagesTr')) if f.endswith('.nii.gz') and not f.startswith('.')])
small, all_ = [], []
for f in imgs:
    lbl = nib.load(os.path.join(MSD,'labelsTr',f))
    m = np.asarray(lbl.dataobj, dtype=np.int32)
    if (m==2).sum() < 100: continue
    r = CM.morphology(m==2)
    if not r: continue
    sp = nib.load(os.path.join(MSD,'imagesTr',f)).header.get_zooms()[:3]
    d = 2*(3*r['volume']*sp[0]*sp[1]*sp[2]/(4*np.pi))**(1/3)
    r['diam_mm'] = d; all_.append(r)
    if d < 25: small.append(r)
print(f"MSD 全部 n={len(all_)}; 真实小肿瘤(<25mm) n={len(small)}")
for k, lab in [('elongation','elong'),('sphericity','sph'),('convexity','conv'),('surface_irr','irr')]:
    vals = [r[k] for r in small]
    print(f"  真实小 {lab}: {np.mean(vals):.2f}±{np.std(vals):.2f}")
import json
json.dump(small, open('small_tumor_morph.json','w'), indent=1, default=str)
print("saved small_tumor_morph.json")
