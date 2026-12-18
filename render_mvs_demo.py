"""Render a demo video from a trained MVS checkpoint.

For each demo scene, runs the trained StaticEncoder on held-out test views
and produces a side-by-side video: [GT input | GS reconstruction | rendered
depth]. Output: workspace_mvs_demo/demo_renders/*.mp4 + a combined reel.

Run (after training): D:/conda-envs/gs/python.exe render_mvs_demo.py
"""
import os
import sys
import glob
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import cv2
from safetensors.torch import load_file
from collections import OrderedDict

from datasets.provider_mvs import MVSDataset


class Opt:
    def __init__(self):
        from configs.options import Options
        self.__dict__.update(Options().__dict__)
        self.root_path = "D:/data/warm_2-mvs-demo"
        self.down_resolution = (720, 1280)
        self.input_frames = 1
        self.output_frames = 1
        self.window_size = 2400
        self.epoch = 0


WORKSPACE = sys.argv[1] if len(sys.argv) > 1 else "workspace_mvs_demo"
CKPT_GLOB = os.path.join(WORKSPACE, "checkpoint_ep*/model.safetensors")
OUT_DIR = os.path.join(WORKSPACE, "demo_renders")


def to_uint8(t):
    """[3,H,W] float [0,1] -> HxWx3 uint8."""
    img = t.clamp(0, 1).cpu().numpy()
    img = (np.transpose(img, (1, 2, 0)) * 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def depth_to_color(d):
    """[1,H,W] or [H,W] depth -> turbo-colored uint8."""
    d = d.squeeze().float().cpu().numpy()
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    if hi - lo < 1e-6:
        hi = lo + 1e-6
    n = np.clip((d - lo) / (hi - lo), 0, 1)
    return cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def main():
    ckpts = sorted(glob.glob(CKPT_GLOB))
    assert ckpts, f"No checkpoint found at {CKPT_GLOB}"
    ckpt = ckpts[-1]
    print(f"Loading checkpoint: {ckpt}")

    opt = Opt()
    from model.encoder_model import StaticEncoder
    model = StaticEncoder(opt).cuda()
    model.eval()

    state = load_file(ckpt)
    new_state = OrderedDict()
    for k, v in state.items():
        if "_orig_mod." in k:
            k = k.replace("_orig_mod.", "")
        new_state[k] = v.float() if opt.mixed_precision != "bf16" else v
    res = model.load_state_dict(new_state, strict=False)
    print(f"  missing: {len(res.missing_keys)}, unexpected: {len(res.unexpected_keys)}")

    # Eval dataset: deterministic evenly-spaced test views
    ds = MVSDataset(opt=opt, training=False, shuffle=False)
    print(f"Scenes: {ds.scenes}")

    os.makedirs(OUT_DIR, exist_ok=True)
    H, W = opt.down_resolution

    all_frames = []   # for the combined reel
    scene_psnrs = []

    with torch.no_grad():
        for si in range(len(ds)):
            sample = ds[si]
            scene = sample["scene"]
            frames = sample["frames"].unsqueeze(0).cuda()   # [1,1,3,H,W]
            depths = sample["depths"].unsqueeze(0).cuda()

            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    {"frames": frames, "depths": depths, "supv_masks": torch.zeros_like(depths),
                     "timestamps": torch.zeros(1, 1).cuda()},
                    step_ratio=1.0,
                )
            gt = frames[0, 0]                    # [3,H,W]
            rec = out["pred_frames"][0, 0].float()  # [3,H,W]
            dep = out["pred_depths"][0, 0].float()  # [1,H,W] or [3,H,W]

            mse = torch.mean((gt - rec) ** 2).item()
            psnr = 10 * np.log10(1.0 / max(mse, 1e-10))
            scene_psnrs.append((scene, psnr))
            print(f"  scene {scene}: PSNR {psnr:.2f} dB")

            # side-by-side panels with labels
            gt_img = to_uint8(gt)
            rec_img = to_uint8(rec)
            dep_img = depth_to_color(dep) if dep.shape[0] in (1, 3) else np.zeros((H, W, 3), np.uint8)
            dep_img = cv2.resize(dep_img, (W, H))

            cv2.putText(gt_img, "GT input", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            cv2.putText(rec_img, "GS recon", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            cv2.putText(dep_img, "depth", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            cv2.putText(rec_img, f"scene {scene}  {psnr:.1f}dB", (20, H - 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            panel = np.concatenate([gt_img, rec_img, dep_img], axis=1)  # [H, 3W, 3]
            all_frames.append(panel)

            # per-scene video: sweep a few extra test views
            per_scene = [panel]
            meta = ds.scene_meta[si]
            n_views = meta["test"]["n_frames"]
            idxs = np.linspace(0, n_views - 1, min(12, n_views), dtype=int)
            for vi in idxs:
                fr = meta["test"]["frames"][vi]
                from PIL import Image
                import torchvision.transforms as tf
                img = tf.Compose([tf.Resize((H, W)), tf.ToTensor()])(
                    Image.open(fr["image_path"]).convert("RGB"))
                f2 = img.unsqueeze(0).unsqueeze(0).cuda()
                d2 = (1.0 + 0.01 * torch.rand(1, 1, H, W)).cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o2 = model({"frames": f2, "depths": d2,
                                "supv_masks": torch.zeros_like(d2),
                                "timestamps": torch.zeros(1, 1).cuda()}, step_ratio=1.0)
                p2 = np.concatenate(
                    [to_uint8(f2[0, 0]), to_uint8(o2["pred_frames"][0, 0].float()),
                     depth_to_color(o2["pred_depths"][0, 0].float())], axis=1)
                per_scene.append(p2)
            path = os.path.join(OUT_DIR, f"demo_{scene}.mp4")
            write_video(path, per_scene, fps=3)
            print(f"    wrote {path} ({len(per_scene)} frames)")

    # combined reel: hold each scene panel
    reel = [f for f in all_frames for _ in range(18)]
    reel_path = os.path.join(OUT_DIR, "demo_reel.mp4")
    write_video(reel_path, reel, fps=6)
    print(f"\nCombined reel: {reel_path}")

    print("\n" + "=" * 60)
    print("DEMO RENDER COMPLETE")
    print("=" * 60)
    for scene, psnr in scene_psnrs:
        print(f"  scene {scene}: {psnr:.2f} dB")


def write_video(path, frames, fps=6):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


if __name__ == "__main__":
    main()
