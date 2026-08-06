import os, numpy as np, nibabel as nib, SimpleITK as sitk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT='D:/code/JHU_CA/output_nifti/gradient'; OUT=os.path.join(ROOT,'comparison')
os.makedirs(OUT,exist_ok=True)
seed=42; steps_list=[50,100,200]
# Input pancreas mask reconstructs the exact crops used by gen_gradient_nifti.py.
lbl=sitk.ReadImage('G:/JHU_CA/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz')
full_mask=sitk.GetArrayFromImage(lbl).astype(np.int32)
zs,ys,xs=np.where(full_mask>0)
orig_bounds=(zs.min(),zs.max(),ys.min(),ys.max(),xs.min(),xs.max())
v2_bounds=(max(zs.min()-5,0),min(zs.max()+6,full_mask.shape[0])-1,
           max(ys.min()-5,0),min(ys.max()+6,full_mask.shape[1])-1,
           max(xs.min()-5,0),min(xs.max()+6,full_mask.shape[2])-1)

def place(arr,bounds):
 z0,z1,y0,y1,x0,x1=bounds
 out=np.zeros(full_mask.shape,dtype=arr.dtype)
 out[z0:z1+1,y0:y1+1,x0:x1+1]=arr
 return out

def get(tag,steps):
 d=os.path.join(ROOT,f'{tag}_S{steps}_seed{seed}')
 ct=nib.load(os.path.join(d,'ct.nii.gz')).get_fdata()
 st=nib.load(os.path.join(d,'state.nii.gz')).get_fdata()
 bounds=orig_bounds if tag=='original' else v2_bounds
 return ct,place(st,bounds)
# same full-volume slice: select slice with max combined tumor occupancy
slices=[]
for tag in ['original','v2']:
 for s in steps_list:
  _,st=get(tag,s); slices.append(st)
z=max(range(full_mask.shape[0]),key=lambda k:sum(((a[k]>=10)&(a[k]<160)).sum() for a in slices))
fig,axes=plt.subplots(2,3,figsize=(18,11))
for i,tag in enumerate(['original','v2']):
 for j,s in enumerate(steps_list):
  ct,st=get(tag,s); ax=axes[i,j]
  ax.imshow(ct[z],cmap='gray',origin='lower',vmin=-80,vmax=220)
  live=(st[z]>=10)&(st[z]<160); nec=st[z]==-1
  ov=np.zeros((*live.shape,4),np.float32); ov[...,0]=.95;ov[...,1]=.12;ov[...,2]=.08;ov[...,3]=live*.65;ax.imshow(ov,origin='lower')
  no=np.zeros((*nec.shape,4),np.float32);no[...,2]=1;no[...,3]=nec*.8;ax.imshow(no,origin='lower')
  ax.set_title(f'{tag} | S{s} | z={z}\nred=viable, blue=necrotic',fontsize=11);ax.axis('off')
fig.suptitle('Strict full-volume aligned comparison | same case and seed',fontsize=15,fontweight='bold');plt.tight_layout(rect=[0,0,1,.95]);fig.savefig(os.path.join(OUT,'original_vs_v2_gradient_seed42_aligned.png'),dpi=180);plt.close(fig)
# S200 orthogonal at V2 centroid, both aligned
fig,axes=plt.subplots(2,3,figsize=(18,11))
for i,tag in enumerate(['original','v2']):
 ct,st=get(tag,200); live=st>=10; zc,yc,xc=np.round(np.mean(np.argwhere(live),axis=0)).astype(int)
 views=[ct[zc],ct[:,yc,:],ct[:,:,xc]]; ms=[live[zc],live[:,yc,:],live[:,:,xc]]; ns=[st[zc]==-1,st[:,yc,:]==-1,st[:,:,xc]==-1]
 for j in range(3):
  ax=axes[i,j];ax.imshow(views[j],cmap='gray',origin='lower',vmin=-80,vmax=220)
  ov=np.zeros((*ms[j].shape,4),np.float32);ov[...,0]=.95;ov[...,1]=.12;ov[...,2]=.08;ov[...,3]=ms[j]*.65;ax.imshow(ov,origin='lower')
  no=np.zeros((*ns[j].shape,4),np.float32);no[...,2]=1;no[...,3]=ns[j]*.8;ax.imshow(no,origin='lower');ax.set_title(f'{tag} S200 | {"axial" if j==0 else "coronal" if j==1 else "sagittal"}',fontsize=11);ax.axis('off')
fig.suptitle('Strict full-volume aligned S200 orthogonal comparison',fontsize=15,fontweight='bold');plt.tight_layout(rect=[0,0,1,.95]);fig.savefig(os.path.join(OUT,'original_vs_v2_S200_orthogonal_aligned.png'),dpi=180);plt.close(fig)
print('saved aligned figures')
print('original_bounds',orig_bounds);print('v2_bounds',v2_bounds);print('z',z)
PYEOF
