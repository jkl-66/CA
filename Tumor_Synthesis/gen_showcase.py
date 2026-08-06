"""生成代表性结果 + 高质量可视化（含病患 condition + 宿主萎缩）。"""
import os, sys
import numpy as np
import torch
import SimpleITK as sitk
from scipy.ndimage import label as ndlabel
from sklearn.decomposition import PCA

os.environ['PATH'] = (r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';'
    + os.environ.get('PATH', ''))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))
from run_interaction_v2 import run_bidirectional
from export_3d import smooth_tumor_mask, map_tumor_to_ct, apply_host_response_to_ct
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib import font_manager
_font = None
for fn in ['SimHei','Microsoft YaHei','Noto Sans SC']:
    try: font_manager.findfont(fn, fallback_to_default=False); _font=fn; break
    except: pass
if _font: matplotlib.rcParams['font.sans-serif']=[_font,'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus']=False

DATA_DIR="G:/JHU_CA"; OUT="D:/code/JHU_CA/output_showcase"
os.makedirs(OUT, exist_ok=True)
atrophy_cmap=mcolors.LinearSegmentedColormap.from_list('atrophy',['#FFFFFF','#FFEEAA','#FFAA44','#DD2200','#880000'])

ct=sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
lbl=sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
img=sitk.GetArrayFromImage(ct).astype(np.float32)
mask=sitk.GetArrayFromImage(lbl).astype(np.int32)
if mask.shape[0]>img.shape[0]: mask=mask[:img.shape[0]]
zs,ys,xs=np.where(mask>0)
z0,z1=max(zs.min()-5,0),min(zs.max()+6,img.shape[0])
y0,y1=max(ys.min()-5,0),min(ys.max()+6,img.shape[1])
x0,x1=max(xs.min()-5,0),min(xs.max()+6,img.shape[2])
ct_crop=img[z0:z1,y0:y1,x0:x1].copy()
mask_crop=mask[z0:z1,y0:y1,x0:x1]
sel=(mask_crop>0)

# 3 个代表性结果
configs = [
    ("低风险·早期", dict(seed=42, steps=80, bidirectional=False,
        patient={'age':45,'sex':'F','smoker':False,'bmi':22,'diabetes':False})),
    ("高风险·中期", dict(seed=42, steps=150, bidirectional=True,
        patient={'age':75,'sex':'M','smoker':True,'bmi':32,'diabetes':True})),
    ("高风险·进展", dict(seed=777, steps=200, bidirectional=True,
        patient={'age':75,'sex':'M','smoker':True,'bmi':32,'diabetes':True})),
]

for tag, cfg in configs:
    res = run_bidirectional(ct_crop, mask_crop, sel, steps=cfg['steps'],
                            bidirectional=cfg['bidirectional'], seed=cfg['seed'],
)
    s = res['state']
    tumor,_ = smooth_tumor_mask(s, threshold=10, sigma=0.8); tumor[~sel]=0
    A = res['host'].A if res['host'] else None
    ct_syn, dh = map_tumor_to_ct(ct_crop, s, tumor, delta_hu=None, early=cfg['steps']<100)
    ct_host = apply_host_response_to_ct(ct_syn, A, sel, tumor) if A is not None else ct_syn

    n = tumor.sum(); d = 2*(3*n*0.859**3/(4*np.pi))**(1/3)
    tz,ty,tx = np.where(tumor>0)
    ev = PCA(n_components=3).fit(np.stack([tz,ty,tx],axis=1)).explained_variance_
    elong = ev[0]/ev[2] if ev[2]>0 else 1
    dead=(s==-1).sum()
    atr=((A<0.8)&sel).sum() if A is not None else 0
    print(f"{tag}: 肿瘤={n}vox d={d:.0f}mm elong={elong:.2f} 坏死={dead} 萎缩={atr}")

    # 6 面板
    bz = int(np.median(tz)) if len(tz) else ct_crop.shape[0]//2
    by = int(np.median(ty)) if len(ty) else ct_crop.shape[1]//2
    bx = int(np.median(tx)) if len(tx) else ct_crop.shape[2]//2
    fig, ax = plt.subplots(2, 3, figsize=(19, 11))
    # 轴向 CT+肿瘤
    ax[0,0].imshow(ct_crop[bz], cmap='gray', origin='lower', vmin=-80, vmax=200)
    ov=np.zeros((*ct_crop[bz].shape,4),dtype=np.float32)
    ov[...,0]=1.0; ov[...,3]=(tumor[bz]>0).astype(float)*0.6
    ax[0,0].imshow(ov, origin='lower')
    ax[0,0].set_title(f'(a) 原始 CT + 肿瘤(红) z={bz}',fontsize=11); ax[0,0].axis('off')
    # 合成CT（含萎缩）
    ax[0,1].imshow(ct_host[bz], cmap='gray', origin='lower', vmin=-80, vmax=200)
    atr_sl=((A<0.95)&sel&(tumor==0)) if A is not None else np.zeros_like(sel)
    ov2=np.zeros((*ct_host[bz].shape,4),dtype=np.float32)
    ov2[...,0]=1.0;ov2[...,1]=0.8;ov2[...,3]=(atr_sl[bz]).astype(float)*0.5
    ax[0,1].imshow(ov2, origin='lower')
    ax[0,1].set_title('(b) 合成 CT：肿瘤低密度 + 萎缩(黄)',fontsize=11); ax[0,1].axis('off')
    # A场
    if A is not None:
        A_sl=np.full_like(ct_crop[bz],np.nan); A_sl[sel[bz]]=A[bz][sel[bz]]
        im=ax[0,2].imshow(A_sl,cmap=atrophy_cmap,origin='lower',vmin=0.4,vmax=1.0)
        ax[0,2].set_title('(c) 胰腺响应场 A（萎缩=红）',fontsize=11)
        plt.colorbar(im,ax=ax[0,2],fraction=0.046)
    else:
        ax[0,2].text(0.5,0.5,'无宿主响应',ha='center'); ax[0,2].set_title('(c) 无响应场',fontsize=11)
    ax[0,2].axis('off')
    # 冠状面
    ax[1,0].imshow(ct_host[:,by,:],cmap='gray',origin='lower',vmin=-80,vmax=200)
    cov=np.zeros((*ct_host[:,by,:].shape,4),dtype=np.float32)
    cov[...,0]=1.0;cov[...,3]=(tumor[:,by,:]>0).astype(float)*0.6
    ax[1,0].imshow(cov,origin='lower')
    ax[1,0].set_title('(d) 冠状面 CT+肿瘤',fontsize=11); ax[1,0].axis('off')
    # 矢状面
    ax[1,1].imshow(ct_host[:,:,bx],cmap='gray',origin='lower',vmin=-80,vmax=200)
    sov=np.zeros((*ct_host[:,:,bx].shape,4),dtype=np.float32)
    sov[...,0]=1.0;sov[...,3]=(tumor[:,:,bx]>0).astype(float)*0.6
    ax[1,1].imshow(sov,origin='lower')
    ax[1,1].set_title('(e) 矢状面 CT+肿瘤',fontsize=11); ax[1,1].axis('off')
    # 3D投影
    proj=tumor.max(axis=0)
    ax[1,2].imshow(proj,cmap='Reds',origin='lower',interpolation='bilinear')
    ax[1,2].set_title(f'(f) 3D z-投影 {n}vox',fontsize=11); ax[1,2].axis('off')
    plt.suptitle(f'{tag} | 肿瘤 {n}vox d={d:.0f}mm elong={elong:.2f} | 坏死{dead} 萎缩{atr}',fontsize=14,fontweight='bold')
    plt.tight_layout(rect=[0,0,1,0.94])
    plt.savefig(os.path.join(OUT, f"showcase_{cfg['seed']}.png"), dpi=170, bbox_inches='tight')
    plt.close()
print(f"\n输出: {OUT}/showcase_*.png")
