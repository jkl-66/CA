"""检测 AI 评测闭环：健康 vs 早期肿瘤 vs 晚期肿瘤 2D 切片分类。
验证我们的早期表型是"困难但可学习"的样本（接近等密度，检测器 AUC 低但 >0.5）。

测试：用简单判别特征（HU 统计 + 局部方差）训练逻辑回归，
比较三类切片的可分性 AUC：
  - 健康 vs 晚期：AUC 应高（晚期明显低密度）
  - 健康 vs 早期：AUC 应中等（部分等密度，难检测）
"""
import os, sys
import numpy as np
import torch
import SimpleITK as sitk
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from scipy.ndimage import gaussian_filter

os.environ['PATH'] = (r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';'
    + os.environ.get('PATH', ''))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))
from run_interaction_v2 import run_bidirectional
from export_3d import smooth_tumor_mask, map_tumor_to_ct

DATA_DIR = "G:/JHU_CA"
ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
img = sitk.GetArrayFromImage(ct).astype(np.float32)
mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]
zs, ys, xs = np.where(mask > 0)
z0, z1 = max(zs.min()-5,0), min(zs.max()+6, img.shape[0])
y0, y1 = max(ys.min()-5,0), min(ys.max()+6, img.shape[1])
x0, x1 = max(xs.min()-5,0), min(xs.max()+6, img.shape[2])
ct_crop = img[z0:z1, y0:y1, x0:x1].copy()
mask_crop = mask[z0:z1, y0:y1, x0:x1]
sel = (mask_crop > 0)


def extract_features(slices):
    """从 2D 切片提取判别特征：HU 统计 + 纹理。"""
    feats = []
    for sl in slices:
        sl = sl.astype(np.float32)
        # 胰腺窗口内统计
        f = [
            sl.mean(), sl.std(),
            np.percentile(sl, 10), np.percentile(sl, 50), np.percentile(sl, 90),
            (sl < 60).mean(),          # 低密度占比
            np.abs(gaussian_filter(sl, 1) - sl).std(),  # 纹理
        ]
        feats.append(f)
    return np.array(feats)


def collect_pancreas_slices(ct_vol, sel_vol, tumor_vol, min_pan=300):
    """收集含胰腺的轴向切片（裁剪到胰腺bbox）。"""
    zs, ys, xs = np.where(sel_vol)
    y0, y1 = ys.min(), ys.max(); x0, x1 = xs.min(), xs.max()
    slices, labels = [], []
    for z in range(zs.min(), zs.max()+1):
        pan_slice = sel_vol[z, y0:y1+1, x0:x1+1]
        if pan_slice.sum() < min_pan:
            continue
        ct_sl = ct_vol[z, y0:y1+1, x0:x1+1]
        tum_sl = tumor_vol[z, y0:y1+1, x0:x1+1] if tumor_vol is not None else np.zeros_like(pan_slice)
        slices.append(ct_sl)
        labels.append(1 if tum_sl.sum() > 20 else 0)  # 含肿瘤=1
    return slices, labels


print("=== 检测 AI 评测：健康 vs 早期 vs 晚期切片分类 ===")

# 收集三类数据
# 1. 健康（原始 CT，无肿瘤）
healthy_slices, healthy_labels = collect_pancreas_slices(ct_crop, sel, None)
# 2. 早期肿瘤（steps=80, 等密度早期）
early_slices, early_labels = [], []
for seed in [42, 7, 123, 2024, 777]:
    res = run_bidirectional(ct_crop, mask_crop, sel, steps=80, bidirectional=False, seed=seed)
    s = res['state']
    tumor, _ = smooth_tumor_mask(s, threshold=10, sigma=0.8); tumor[~sel] = 0
    ct_syn, _ = map_tumor_to_ct(ct_crop, s, tumor, delta_hu=None, early=True)
    sl, lb = collect_pancreas_slices(ct_syn, sel, tumor)
    early_slices.extend(sl); early_labels.extend(lb)
# 3. 晚期肿瘤（steps=200, 晚期低密度）
late_slices, late_labels = [], []
for seed in [42, 7]:
    res = run_bidirectional(ct_crop, mask_crop, sel, steps=200, bidirectional=False, seed=seed)
    s = res['state']
    tumor, _ = smooth_tumor_mask(s, threshold=10, sigma=0.8); tumor[~sel] = 0
    ct_syn, _ = map_tumor_to_ct(ct_crop, s, tumor, delta_hu=None, early=False)
    sl, lb = collect_pancreas_slices(ct_syn, sel, tumor)
    late_slices.extend(sl); late_labels.extend(lb)

print(f"健康切片: {len(healthy_slices)}, 早期含肿瘤: {sum(early_labels)}/{len(early_labels)}, 晚期含肿瘤: {sum(late_labels)}/{len(late_labels)}")

# 检测任务：区分"含肿瘤切片" vs "健康切片"
def eval_detection(pos_slices, pos_labels, neg_slices, name):
    X_pos = extract_features([sl for sl, lb in zip(pos_slices, pos_labels) if lb == 1])
    X_neg = extract_features(neg_slices)
    if len(X_pos) < 20 or len(X_neg) < 20:
        print(f"  {name}: 数据不足 ({len(X_pos)} pos)")
        return
    y = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))])
    X = np.concatenate([X_pos, X_neg])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    clf = LogisticRegression(max_iter=500)
    clf.fit(Xtr, ytr)
    auc = roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])
    print(f"  {name}: 检测 AUC = {auc:.3f}")

print("\n--- 检测难度对比 ---")
eval_detection(late_slices, late_labels, healthy_slices, "晚期肿瘤 vs 健康")
eval_detection(early_slices, early_labels, healthy_slices, "早期肿瘤 vs 健康")
