"""Smoke test: MVS dataloader + GSPredictor forward/backward at 720x1280.

Validates that the full model path (encoder -> upsampler -> GSPM decoder)
works at 720x1280 with window_size=2400, input_frames=1 — the config that
train.py mvs would use. The orthographic rasterizer (diff_gaussian_rasterization_
kiui_orth) is NOT exercised here since it's a separately-compiled CUDA ext;
the renderer's resolution logic is parameterized by opt.down_resolution and
was verified by code audit.

Run with the gs conda env:
    D:/conda-envs/gs/python.exe test_mvs_720_smoke.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from datasets.provider_mvs import MVSDataset


class Opt:
    """Real Options from configs/options.py with mvs 720x1280 overrides."""
    def __init__(self):
        from configs.options import Options
        base = Options()
        self.__dict__.update(base.__dict__)
        # mvs 720x1280 overrides (mirror config_defaults['mvs'])
        self.root_path = "D:/data/warm_2-mvs"
        self.down_resolution = (720, 1280)
        self.input_frames = 1        # MUST be 1 (PSUpsamplerBlock view_num)
        self.output_frames = 1
        self.window_size = 2400      # must divide 14400 and 57600


def main():
    assert torch.cuda.is_available(), "CUDA required"
    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}, "
          f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # ------------------------------------------------------------------
    # 1. Dataloader at 720x1280
    # ------------------------------------------------------------------
    print("\n[1] Dataloader @ 720x1280 ...")
    opt = Opt()
    ds = MVSDataset(opt=opt, training=True, shuffle=True)
    print(f"    scenes: {len(ds)}")
    sample = ds[0]
    frames = sample["frames"]      # [V=1, 3, 720, 1280]
    depths = sample["depths"]      # [V=1, 1, 720, 1280]
    print(f"    frames {tuple(frames.shape)}, depths {tuple(depths.shape)}")
    assert frames.shape == (1, 3, 720, 1280)
    assert depths.shape == (1, 1, 720, 1280)

    # ------------------------------------------------------------------
    # 2. Build GSPredictor
    # ------------------------------------------------------------------
    print("\n[2] Building GSPredictor ...")
    from model.model_utils import GSPredictor
    model = GSPredictor(opt).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    trainable params: {n_params / 1e6:.1f}M")

    # ------------------------------------------------------------------
    # 3. Forward
    # ------------------------------------------------------------------
    print("\n[3] Forward @ 720x1280 (bf16 autocast + checkpointing) ...")
    x = frames.unsqueeze(0).to(dev)      # [B=1, V=1, 3, 720, 1280]
    d = depths.unsqueeze(0).to(dev)      # [B=1, V=1, 1, 720, 1280]

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out, prior = model(x, d)
    torch.cuda.synchronize()
    fwd_t = time.time() - t0

    pred_gs = out["pred_gs"]
    print(f"    forward time: {fwd_t:.2f}s")
    print(f"    pred_gs keys: {list(pred_gs.keys())}")
    for k, v in pred_gs.items():
        if isinstance(v, torch.Tensor):
            print(f"      {k:15s} {tuple(v.shape)}")
    n_gauss = pred_gs["xyz_static"].shape[1] if "xyz_static" in pred_gs \
        else list(pred_gs.values())[0].shape[1]
    print(f"    gaussians predicted: {n_gauss} (expect 360*640=230400)")

    peak_fwd = torch.cuda.max_memory_allocated() / 1024**3
    print(f"    peak VRAM after forward: {peak_fwd:.2f} GB")

    # ------------------------------------------------------------------
    # 4. Backward
    # ------------------------------------------------------------------
    print("\n[4] Backward ...")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    loss = sum(v.float().mean() for v in pred_gs.values()
               if isinstance(v, torch.Tensor) and v.requires_grad)
    if not torch.is_tensor(loss):
        loss = pred_gs[list(pred_gs.keys())[0]].float().mean()
    loss = loss.backward()
    torch.cuda.synchronize()
    bwd_t = time.time() - t0
    peak_bwd = torch.cuda.max_memory_allocated() / 1024**3
    n_grads = sum(1 for p in model.parameters()
                  if p.grad is not None and p.grad.abs().sum() > 0)
    n_total = sum(1 for p in model.parameters() if p.requires_grad)
    print(f"    backward time: {bwd_t:.2f}s")
    print(f"    peak VRAM during backward: {peak_bwd:.2f} GB")
    print(f"    params with nonzero grad: {n_grads}/{n_total}")

    # ------------------------------------------------------------------
    # 5. Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SMOKE TEST PASSED" if n_grads > 0 else "WARNING: no grads flowed")
    print("=" * 60)
    print(f"resolution    : 720x1280 (tokens={14400}, gaussians={n_gauss})")
    print(f"window_size   : {opt.window_size} (14400 % {opt.window_size} = "
          f"{14400 % opt.window_size}, 57600 % {opt.window_size} = "
          f"{57600 % opt.window_size})")
    print(f"fwd/bwd time  : {fwd_t:.2f}s / {bwd_t:.2f}s (B=1)")
    print(f"peak VRAM     : fwd {peak_fwd:.2f} GB, bwd {peak_bwd:.2f} GB")
    print(f"headroom      : {20.0 - max(peak_fwd, peak_bwd):.1f} GB free of 20 GB")


if __name__ == "__main__":
    main()
