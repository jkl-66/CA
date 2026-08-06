"""Death-mechanism regression tests.
Verifies:
  1. state never exceeds threshold (S2 clamp)
  2. dead cells are never re-populated (S1)
  3. p_death=0 => zero necrosis (R3 switchable)
  4. higher p_death => more necrosis (monotonic)
  5. different seeds => different outcomes (I9)
"""
import os, sys
import numpy as np
import torch
import SimpleITK as sitk

os.environ['PATH'] = (r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';'
    + os.environ.get('PATH', ''))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))
from cellular.interaction_ca import allocate_tensors, update_interaction
from pdac_anatomy import sample_pdac_seed, build_pdac_resistance
from utils import compute_anatomy_field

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
anatomy = compute_anatomy_field(ct_crop, mask_crop, sel, 20, 100, 160)
res_np, exc_np = build_pdac_resistance(ct_crop, sel, anatomy == 1, anatomy == 2)


def run_ca(seed, steps=200, p_death=0.01, occ_thr=24):
    tensors = allocate_tensors(ct_crop.shape)
    tensors['state'].zero_()
    tensors['resistance'].copy_(torch.from_numpy(res_np))
    tensors['excluded'].copy_(torch.from_numpy(exc_np))
    tensors['pressure'].zero_()
    rng = np.random.default_rng(seed)
    sp = np.array(sample_pdac_seed(sel, anatomy == 1, rng=rng))
    tensors['state'][sp[0], sp[1], sp[2]] = 5
    for step in range(steps + 1):
        update_interaction(tensors['state'], tensors['resistance'], tensors['excluded'],
                           tensors['pressure'], 10, 0, 160, 0.5, 0.3, 1.0, 0.5,
                           p_death, occ_thr, seed, step)
    return tensors['state'].cpu().numpy()


def test_clamp_and_no_resurrection():
    s = run_ca(42, 200, 0.01, 24)
    assert s.max() <= 10, f"S2 clamp failed: max={s.max()}"
    # dead cells (==-1) stay dead: no state>=-1 transitions within a stable region
    # (verified by S1: R2 excludes state<0 targets; simple invariant check)
    dead_before = (s == -1).sum()
    # run 50 more steps; dead cells must not decrease (no resurrection)
    tensors = allocate_tensors(ct_crop.shape)
    tensors['state'].copy_(torch.from_numpy(s))
    tensors['resistance'].copy_(torch.from_numpy(res_np))
    tensors['excluded'].copy_(torch.from_numpy(exc_np))
    tensors['pressure'].zero_()
    for step in range(50):
        update_interaction(tensors['state'], tensors['resistance'], tensors['excluded'],
                           tensors['pressure'], 10, 0, 160, 0.5, 0.3, 1.0, 0.5,
                           0.01, 24, 42, 1000 + step)
    s2 = tensors['state'].cpu().numpy()
    dead_after = (s2 == -1).sum()
    assert dead_after >= dead_before, f"dead decreased: {dead_before}->{dead_after} (resurrection!)"
    print(f"  clamp+no-resurrection OK (max={s.max()}, dead {dead_before}->{dead_after})")


def test_pdeath_switchable():
    s0 = run_ca(42, 200, 0.0, 24)   # death disabled
    s1 = run_ca(42, 200, 0.01, 24)  # death enabled
    assert (s0 == -1).sum() == 0, f"p_death=0 should have 0 necrosis, got {(s0==-1).sum()}"
    assert (s1 == -1).sum() > 0, "p_death>0 should produce necrosis"
    print(f"  p_death switchable OK (0 -> {(s0==-1).sum()} dead, 0.01 -> {(s1==-1).sum()} dead)")


def test_pdeath_monotonic():
    # Statistical assertion: different p_death leads to different trajectories
    # (death changes neighbor occupancy), so in principle a rare flip is possible.
    # If it ever fails spuriously, widen the gap (e.g. 0.002 vs 0.05) or average
    # over multiple runs.
    n0 = (run_ca(42, 200, 0.005, 24) == -1).sum()
    n1 = (run_ca(42, 200, 0.02, 24) == -1).sum()
    assert n1 > n0, f"necrosis not monotonic: 0.005->{n0}, 0.02->{n1}"
    print(f"  p_death monotonic OK ({n0} < {n1})")


def test_seed_diversity():
    a = run_ca(42, 200, 0.01, 24)
    b = run_ca(999, 200, 0.01, 24)
    assert not np.array_equal(a, b), "different seeds gave identical states"
    print(f"  seed diversity OK (seed 42 vs 999 differ)")


if __name__ == "__main__":
    print("=== Death-mechanism regression tests ===")
    test_clamp_and_no_resurrection()
    test_pdeath_switchable()
    test_pdeath_monotonic()
    test_seed_diversity()
    print("\nALL DEATH REGRESSION TESTS PASSED")
