"""End-to-end test: full StaticEncoder training step at 720x1280.

Exercises the EXACT train.py model path:
    data -> StaticEncoder.forward (encoder + orth rasterizer + losses) -> backward

Run: D:/conda-envs/gs/python.exe test_mvs_720_e2e.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import torch

from datasets.provider_mvs import MVSDataset, mvs_collate
from torch.utils.data import DataLoader


class Opt:
    def __init__(self):
        from configs.options import Options
        self.__dict__.update(Options().__dict__)
        # mvs 720x1280 config (mirrors config_defaults['mvs'])
        self.root_path = "D:/data/warm_2-mvs"
        self.down_resolution = (720, 1280)
        self.input_frames = 1
        self.output_frames = 1
        self.window_size = 2400
        self.epoch = 0  # set by the train.py loop; needed by loss gating


def main():
    assert torch.cuda.is_available()
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    opt = Opt()
    print("\n[1] Dataloader ...")
    ds = MVSDataset(opt=opt, training=True, shuffle=True)
    loader = DataLoader(ds, batch_size=1, num_workers=0, shuffle=True,
                        collate_fn=mvs_collate, drop_last=True)
    batch = next(iter(loader))
    batch = {k: (v.cuda() if isinstance(v, torch.Tensor) else v)
             for k, v in batch.items()}
    print(f"    batch frames: {tuple(batch['frames'].shape)}")  # [1, 1, 3, 720, 1280]

    print("\n[2] Building StaticEncoder (encoder + rasterizer + LPIPS) ...")
    from model.encoder_model import StaticEncoder
    model = StaticEncoder(opt).cuda()
    model.train()

    print("\n[3] Full forward (train.py path: autocast bf16) ...")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(batch, step_ratio=0.0)
    torch.cuda.synchronize()
    fwd_t = time.time() - t0
    loss = out["loss"]
    print(f"    forward time: {fwd_t:.2f}s")
    print(f"    loss: {loss.item():.4f}")
    print(f"    psnr: {out['psnr'].item():.2f}")
    print(f"    keys: {[k for k in out.keys()]}")
    peak_fwd = torch.cuda.max_memory_allocated() / 1024**3
    print(f"    peak VRAM fwd: {peak_fwd:.2f} GB")

    print("\n[4] Backward ...")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    loss.backward()
    torch.cuda.synchronize()
    bwd_t = time.time() - t0
    peak_bwd = torch.cuda.max_memory_allocated() / 1024**3
    n_grads = sum(1 for p in model.parameters()
                  if p.grad is not None and p.grad.abs().sum() > 0)
    n_total = sum(1 for p in model.parameters() if p.requires_grad)
    print(f"    backward time: {bwd_t:.2f}s")
    print(f"    peak VRAM bwd: {peak_bwd:.2f} GB")
    print(f"    grads: {n_grads}/{n_total}")

    print("\n[5] Optimizer step ...")
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=5e-4, weight_decay=0.05, betas=(0.9, 0.95))
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad()
    print("    optimizer step OK")

    print("\n" + "=" * 60)
    status = "END-TO-END PASSED" if n_grads > 0 else "FAILED: no grads"
    print(status)
    print("=" * 60)
    print(f"resolution : 720x1280, batch 1")
    print(f"loss       : {loss.item():.4f} (random init, MSE+LPIPS+depth)")
    print(f"step time  : {fwd_t + bwd_t:.2f}s (fwd {fwd_t:.2f} + bwd {bwd_t:.2f})")
    print(f"peak VRAM  : {max(peak_fwd, peak_bwd):.2f} GB / 20 GB")
    print(f"est. epoch : ~{(fwd_t + bwd_t) * len(ds) / 60:.0f} min "
          f"({len(ds)} scenes, B=1)")


if __name__ == "__main__":
    main()
