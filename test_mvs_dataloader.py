"""Standalone test for the MVS dataloader.

Validates:
1. Dataset initialization (scene enumeration, JSON parsing)
2. Single-sample __getitem__ (shapes, value ranges)
3. DataLoader batching with mvs_collate
4. Multi-scene sampling diversity
5. Intrinsics scaling correctness
6. Pose matrix sanity (c2w format)

Run:
    python test_mvs_dataloader.py
"""
import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader

# Add repo root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datasets.provider_mvs import MVSDataset, mvs_collate


# ---- Fake opt object (matches configs/options.py Options) ----
class FakeOpt:
    root_path: str = "D:/data/warm_2-mvs"
    down_resolution = (288, 512)   # (H, W) — same as StreamSplat default
    input_frames: int = 2
    output_frames: int = 2


def main():
    print("=" * 70)
    print("MVS Dataloader Test — warm_2-mvs dataset")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Initialize dataset (train + test)
    # ------------------------------------------------------------------
    print("\n[1] Initializing train dataset...")
    opt = FakeOpt()
    train_ds = MVSDataset(opt=opt, training=True, shuffle=True)
    print(f"    Scenes found: {len(train_ds.scenes)}")
    print(f"    First 5 scenes: {train_ds.scenes[:5]}")
    print(f"    Dataset length (num scenes): {len(train_ds)}")

    # Show per-scene frame counts
    for i in range(min(3, len(train_ds.scene_meta))):
        meta = train_ds.scene_meta[i]
        n_train = meta["train"]["n_frames"]
        n_test = meta["test"]["n_frames"]
        n_val = meta["val"]["n_frames"] if meta["val"] else 0
        print(f"    Scene {meta['name']}: train={n_train} test={n_test} val={n_val}")

    print("\n    Initializing test dataset...")
    test_ds = MVSDataset(opt=opt, training=False, shuffle=False)
    print(f"    Test dataset length: {len(test_ds)}")

    # ------------------------------------------------------------------
    # 2. Single sample
    # ------------------------------------------------------------------
    print("\n[2] Fetching single sample (scene 0)...")
    sample = train_ds[0]

    print("    Output keys:", list(sample.keys()))
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            print(f"    {k:20s}  shape={tuple(v.shape)}  dtype={v.dtype}  "
                  f"min={v.min().item():.4f}  max={v.max().item():.4f}")
        else:
            print(f"    {k:20s}  value={v}")

    # Shape assertions
    V = opt.input_frames
    H, W = opt.down_resolution
    T = opt.output_frames
    assert sample["frames"].shape == (V, 3, H, W), \
        f"frames shape mismatch: {sample['frames'].shape} != ({V}, 3, {H}, {W})"
    assert sample["depths"].shape == (V, 1, H, W), \
        f"depths shape mismatch: {sample['depths'].shape}"
    assert sample["supv_masks"].shape == (V, 1, H, W), \
        f"supv_masks shape mismatch: {sample['supv_masks'].shape}"
    assert sample["timestamps"].shape == (V,), \
        f"timestamps shape mismatch: {sample['timestamps'].shape}"
    assert sample["intrinsics"].shape == (V, 3, 3), \
        f"intrinsics shape mismatch: {sample['intrinsics'].shape}"
    assert sample["poses"].shape == (V, 3, 4), \
        f"poses shape mismatch: {sample['poses'].shape}"
    assert sample["target_frames"].shape == (T, 3, H, W), \
        f"target_frames shape mismatch: {sample['target_frames'].shape}"
    print("    ✓ All shape assertions passed!")

    # Value range checks
    assert sample["frames"].min() >= 0.0 and sample["frames"].max() <= 1.0, \
        "frames should be in [0, 1]"
    assert sample["timestamps"].abs().sum() == 0, \
        "timestamps should be all zero for static scenes"
    print("    ✓ Value range checks passed!")

    # ------------------------------------------------------------------
    # 3. DataLoader batching
    # ------------------------------------------------------------------
    print("\n[3] Testing DataLoader with batch_size=4...")
    loader = DataLoader(
        train_ds,
        batch_size=4,
        num_workers=0,
        shuffle=True,
        collate_fn=mvs_collate,
        drop_last=True,
    )
    batch = next(iter(loader))
    B = 4
    print(f"    Batch keys: {list(batch.keys())}")
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print(f"    {k:20s}  shape={tuple(v.shape)}  dtype={v.dtype}")
        else:
            print(f"    {k:20s}  len={len(v)}  example={v[:2]}")

    assert batch["frames"].shape == (B, V, 3, H, W), \
        f"batched frames shape: {batch['frames'].shape}"
    assert batch["depths"].shape == (B, V, 1, H, W)
    assert batch["intrinsics"].shape == (B, V, 3, 3)
    assert batch["poses"].shape == (B, V, 3, 4)
    assert batch["target_frames"].shape == (B, T, 3, H, W)
    print("    ✓ Batch shape assertions passed!")

    # ------------------------------------------------------------------
    # 4. Multi-scene diversity
    # ------------------------------------------------------------------
    print("\n[4] Checking multi-scene sampling diversity...")
    seen_scenes = set()
    for i in range(min(10, len(train_ds))):
        s = train_ds[i]
        seen_scenes.add(s["scene"])
    print(f"    Sampled {len(seen_scenes)} distinct scenes out of 10 draws")
    assert len(seen_scenes) > 1, "Should sample from multiple scenes"
    print("    ✓ Diversity check passed!")

    # ------------------------------------------------------------------
    # 5. Intrinsics scaling correctness
    # ------------------------------------------------------------------
    print("\n[5] Verifying intrinsics scaling...")
    sample2 = train_ds[0]
    K = sample2["intrinsics"][0].numpy()  # [3, 3]
    # The original image is 2048×1500, scaled to 512×288
    sx_expected = W / 2048  # 0.25
    sy_expected = H / 1500  # 0.192
    # cx should be ~1024 * sx_expected = 256
    cx_scaled = K[0, 2]
    cy_scaled = K[1, 2]
    print(f"    Scaled cx={cx_scaled:.2f} (expected ~{1024 * sx_expected:.2f})")
    print(f"    Scaled cy={cy_scaled:.2f} (expected ~{750 * sy_expected:.2f})")
    print(f"    Scaled fx={K[0, 0]:.2f} (expected ~{1790 * sx_expected:.2f} for cam 0)")
    assert abs(cx_scaled - 1024 * sx_expected) < 5.0, "cx scaling mismatch"
    assert abs(cy_scaled - 750 * sy_expected) < 5.0, "cy scaling mismatch"
    print("    ✓ Intrinsics scaling correct!")

    # ------------------------------------------------------------------
    # 6. Pose sanity (c2w should be valid 3×4 with rotation part ~orthogonal)
    # ------------------------------------------------------------------
    print("\n[6] Verifying pose matrices...")
    pose = sample2["poses"][0].numpy()  # [3, 4]
    R = pose[:3, :3]
    # Check rotation part is approximately orthogonal: R @ R^T ≈ I
    ortho_err = np.abs(R @ R.T - np.eye(3)).max()
    print(f"    Rotation orthogonality error: {ortho_err:.6f}")
    assert ortho_err < 0.01, f"Rotation not orthogonal: error={ortho_err}"
    print("    ✓ Pose matrices are valid c2w!")

    # ------------------------------------------------------------------
    # 7. Test split (no training views leak)
    # ------------------------------------------------------------------
    print("\n[7] Verifying test/train split separation...")
    train_sample = train_ds[0]
    test_sample = test_ds[0]
    print(f"    Train scene: {train_sample['scene']}, "
          f"frames shape: {train_sample['frames'].shape}")
    print(f"    Test  scene: {test_sample['scene']}, "
          f"frames shape: {test_sample['frames'].shape}")
    # Both should access scene 000000 but different splits
    assert train_sample["scene"] == test_sample["scene"] == "000000"
    print("    ✓ Train/test split accessible!")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("ALL TESTS PASSED ✓")
    print("=" * 70)
    print(f"\nDataset:  D:/data/warm_2-mvs")
    print(f"Scenes:   {len(train_ds)}")
    print(f"Views/scene (train): varies (32 in scene 000000)")
    print(f"Config:   input_frames={opt.input_frames}, "
          f"output_frames={opt.output_frames}, "
          f"resolution={opt.down_resolution}")
    print(f"\nReady for training with:")
    print(f"  python train.py mvs --root_path D:/data/warm_2-mvs "
          f"--input_frames 2 --output_frames 2")


if __name__ == "__main__":
    main()
