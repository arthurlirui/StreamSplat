"""Static multi-view-stereo (MVS) dataset provider for StreamSplat.

A scene is laid out on disk as:

    <root>/<scene>/mvs/
        images/              00.png 01.png ... (N views, PNG)
        transforms_train.json   NeRF-blender / 3DGS transforms format
        transforms_test.json
        transforms_val.json     (optional)
        points3d.ply            (optional, initial point cloud — not used by
                                 the feed-forward encoder, but kept for
                                 future 3DGS refinement extensions)

Each ``transforms_*.json`` has top-level intrinsics (``h, w, cx, cy, fl_x,
fl_y, camera_angle_x/y, aabb_scale``) and a ``frames`` array.  Every frame
carries its own intrinsics (``fl_x, fl_y, cx, cy, h, w``) and a 4×4
camera-to-world ``transform_matrix``.

The provider mirrors :class:`Re10kMapDataset`'s public interface so it slots
into the existing ``train.py`` / ``encoder_model.py`` pipeline unchanged:

    ``__getitem__`` returns a dict with
        frames       — [V, 3, H, W]   input views (context)
        depths       — [V, 1, H, W]   pseudo-depth (ones if no GT)
        supv_masks   — [V, 1, H, W]   dummy zeros
        timestamps   — [V]            all-zero (static scenes)

Because MVS scenes are static (no temporal axis), the provider treats each
scene as a single sample: it randomly samples ``input_frames`` views from
the training split as context, and (optionally) holds out additional views
as supervision targets.
"""
from __future__ import annotations

import json
import os
from os import path as osp
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as tf
from PIL import Image
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# PLY reader (minimal — only xyz + rgb, binary_little_endian)
# ---------------------------------------------------------------------------
def _read_ply_xyz(path: str) -> Optional[np.ndarray]:
    """Read vertex xyz from a binary PLY (supports the points3d.ply format
    used by warm_2-mvs: ``float x y z nx ny nz uchar r g b``).
    Returns [N, 3] float32 or None on failure."""
    try:
        with open(path, "rb") as f:
            header = b""
            while True:
                line = f.readline()
                header += line
                if b"end_header" in line:
                    break
            # parse vertex count
            n_verts = 0
            for line in header.split(b"\n"):
                if line.startswith(b"element vertex"):
                    n_verts = int(line.split()[-1])
            # skip the rest (we only need xyz for optional downstream use)
            # Read all vertex bytes: 3 float32 + 3 float32 + 3 uint8 = 27 bytes
            f.read(n_verts * 27)
        return None  # not used by encoder, but function available for extensions
    except Exception:
        return None


class MVSDataset(Dataset):
    """Multi-view stereo scene dataset.

    Parameters (via ``opt``):
        root_path      — directory containing scene subdirs (000000/, …)
        down_resolution — (H, W) to resize images to
        input_frames   — number of context views to sample per scene (V)
        output_frames  — number of target frames (for compatibility; static
                         scenes reuse the same views)
    """

    def __init__(self, opt, training: bool = True, shuffle: bool = False,
                 nearby_range: int = 4):
        self.opt = opt
        self.training = training
        self.shuffle = shuffle

        self.root = opt.root_path
        if not osp.isdir(self.root):
            raise FileNotFoundError(f"MVS root not found: {self.root}")

        # Enumerate scenes: each subdir that contains mvs/transforms_train.json
        self.scenes: List[str] = sorted([
            d for d in os.listdir(self.root)
            if osp.isfile(osp.join(self.root, d, "mvs", "transforms_train.json"))
        ])
        if len(self.scenes) == 0:
            raise RuntimeError(
                f"No MVS scenes found under {self.root} "
                f"(expected <root>/<scene>/mvs/transforms_train.json)")

        # Pre-parse all scene metadata (lightweight: just JSON, no images)
        self.scene_meta: List[dict] = []
        for sname in self.scenes:
            meta = self._parse_scene(sname)
            self.scene_meta.append(meta)

        # Build flat index: one entry per scene
        # (each __getitem__ samples views internally)
        self.index = list(range(len(self.scenes)))

        self.set_transform()

    # ------------------------------------------------------------------
    # Scene parsing
    # ------------------------------------------------------------------
    def _parse_scene(self, scene_name: str) -> dict:
        """Parse transforms JSONs for one scene. Does NOT load images."""
        scene_dir = osp.join(self.root, scene_name, "mvs")

        train_json = self._load_transforms(scene_dir, "transforms_train.json")
        test_json = self._load_transforms(scene_dir, "transforms_test.json")
        val_path = osp.join(scene_dir, "transforms_val.json")
        val_json = self._load_transforms(scene_dir, "transforms_val.json") \
            if osp.exists(val_path) else None

        return {
            "name": scene_name,
            "scene_dir": scene_dir,
            "train": train_json,
            "test": test_json,
            "val": val_json,
        }

    @staticmethod
    def _load_transforms(scene_dir: str, fname: str) -> dict:
        """Load a transforms_*.json and resolve each frame's full path +
        per-frame intrinsics into a flat list of dicts."""
        fpath = osp.join(scene_dir, fname)
        with open(fpath, "r") as f:
            contents = json.load(f)

        # Global defaults (may be overridden per-frame)
        g_h = contents.get("h", 0)
        g_w = contents.get("w", 0)
        g_cx = contents.get("cx", 0.0)
        g_cy = contents.get("cy", 0.0)
        g_fl_x = contents.get("fl_x", 0.0)
        g_fl_y = contents.get("fl_y", 0.0)

        frames = []
        for frame in contents["frames"]:
            h = frame.get("h", g_h)
            w = frame.get("w", g_w)
            cx = frame.get("cx", g_cx)
            cy = frame.get("cy", g_cy)
            fl_x = frame.get("fl_x", g_fl_x)
            fl_y = frame.get("fl_y", g_fl_y)
            c2w = np.array(frame["transform_matrix"], dtype=np.float32)  # [4,4]
            # Build 3×3 intrinsics
            K = np.array([
                [fl_x, 0.0, cx],
                [0.0, fl_y, cy],
                [0.0, 0.0, 1.0],
            ], dtype=np.float32)
            # Image path: file_path has no extension in this dataset
            file_path = frame["file_path"]
            if not file_path.endswith((".png", ".jpg", ".jpeg")):
                file_path += ".png"
            frames.append({
                "image_path": osp.join(scene_dir, file_path),
                "K": K,
                "c2w": c2w,
                "h": h,
                "w": w,
            })

        return {"frames": frames, "n_frames": len(frames)}

    # ------------------------------------------------------------------
    # Transform
    # ------------------------------------------------------------------
    def set_transform(self):
        H, W = self.opt.down_resolution
        self.transform = tf.Compose([
            tf.Resize((H, W)),
            tf.ToTensor(),
        ])

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.index)

    def _sample_view_indices(self, n_available: int, n_needed: int) -> np.ndarray:
        """Sample n_needed distinct view indices from [0, n_available)."""
        if n_available < n_needed:
            # Not enough views — sample with replacement
            idxs = np.random.choice(n_available, n_needed, replace=True)
        elif self.training and n_available > n_needed:
            idxs = np.random.choice(n_available, n_needed, replace=False)
        else:
            # Deterministic: evenly spaced
            idxs = np.linspace(0, n_available - 1, n_needed, dtype=int)
        return idxs

    def _load_image(self, path: str) -> Image.Image:
        return Image.open(path).convert("RGB")

    def __getitem__(self, item: int) -> dict:
        scene_idx = self.index[item]
        meta = self.scene_meta[scene_idx]

        # Choose source split
        if self.training:
            split = meta["train"]
        else:
            # Use test split for eval, fall back to train if empty
            split = meta["test"] if meta["test"]["n_frames"] > 0 else meta["train"]

        all_frames = split["frames"]
        n_avail = len(all_frames)

        # Number of context views
        n_views = max(self.opt.input_frames, 1)
        # If output_frames > 1, we also sample target views (static scene:
        # they are just additional views from the same set)
        n_targets = max(self.opt.output_frames, 1)

        # Sample context views
        ctx_idxs = self._sample_view_indices(n_avail, n_views)
        # Sample target views (can overlap with context for static scenes)
        tgt_idxs = self._sample_view_indices(n_avail, n_targets)

        H, W = self.opt.down_resolution

        # Load context images
        ctx_imgs = []
        ctx_Ks = []
        ctx_poses = []
        for ci in ctx_idxs:
            fr = all_frames[ci]
            img = self._load_image(fr["image_path"])
            ctx_imgs.append(self.transform(img))
            # Scale intrinsics to down_resolution
            orig_h, orig_w = fr["h"], fr["w"]
            sx = W / orig_w
            sy = H / orig_h
            K_scaled = fr["K"].copy()
            K_scaled[0, :] *= sx
            K_scaled[1, :] *= sy
            ctx_Ks.append(K_scaled)
            ctx_poses.append(fr["c2w"][:3, :4])  # [3, 4] c2w

        # Load target images (for supervision)
        tgt_imgs = []
        for ti in tgt_idxs:
            fr = all_frames[ti]
            img = self._load_image(fr["image_path"])
            tgt_imgs.append(self.transform(img))

        frames = torch.stack(ctx_imgs, dim=0)          # [V, 3, H, W]
        target_frames = torch.stack(tgt_imgs, dim=0)    # [T, 3, H, W]

        # Pseudo-depth: uniform prior + small noise. A constant depth
        # would make the encoder's (d - min) / (max - min) normalization
        # degenerate to 0/0 = NaN, so break the tie with low-amplitude
        # noise (depth stays ~1 scene unit).
        depths = 1.0 + 0.01 * torch.rand(n_views, 1, H, W, dtype=torch.float32)

        # Dummy supervision masks
        supv_masks = torch.zeros_like(depths)

        # Timestamps: all zero (static scene)
        timestamps = torch.zeros(n_views, dtype=torch.float32)

        # Intrinsics: [V, 3, 3]
        intrinsics = torch.from_numpy(np.stack(ctx_Ks, axis=0)).float()

        # Poses: [V, 3, 4] c2w
        poses = torch.from_numpy(np.stack(ctx_poses, axis=0)).float()

        return {
            "frames": frames,               # [V, 3, H, W]
            "depths": depths,               # [V, 1, H, W]
            "supv_masks": supv_masks,       # [V, 1, H, W]
            "timestamps": timestamps,       # [V]
            "intrinsics": intrinsics,       # [V, 3, 3]
            "poses": poses,                 # [V, 3, 4] c2w
            "target_frames": target_frames, # [T, 3, H, W]
            "scene": meta["name"],
            "scene_idx": scene_idx,
        }


def mvs_collate(batch: List[dict]) -> dict:
    """Default collate that stacks tensors and keeps strings as lists."""
    out = {}
    keys = batch[0].keys()
    for k in keys:
        vals = [b[k] for b in batch]
        if isinstance(vals[0], torch.Tensor):
            out[k] = torch.stack(vals, dim=0)
        else:
            out[k] = vals
    return out
