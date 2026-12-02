"""
The three backdoor attacks, ported from BackdoorBench (https://github.com/SCLBD/backdoorbench)
with the same default hyperparameters, but rewritten to run fast:

  * SIG and ReFool change pixels only, so we poison the chosen images ONCE up front
    (numpy, a few seconds) instead of inside a DataLoader every epoch.
  * WaNet has to be applied per batch (its "noise mode" draws fresh random warps),
    so it runs on the GPU with F.grid_sample, exactly as BackdoorBench does.

Source files these follow:
  attack/sig.py      + utils/bd_img_transform/sig.py        (clean-label, delta=40, f=6)
  attack/refool.py   (dirty-label, alpha_t=0.4, ghost_rate=0.49, BackdoorBench's 200 R_adv images)
  attack/wanet.py    (k=4, s=0.5, grid_rescale=1, cross_ratio=2)
"""
import os
import random

import cv2
import numpy as np
import scipy.stats as st
import torch
import torch.nn.functional as F
from PIL import Image


# --------------------------------------------------------------------------- SIG
def sig_poison(imgs_uint8, delta=40, f=6):
    """imgs: (N,H,W,3) uint8 -> same shape with a horizontal sinusoid added."""
    w = imgs_uint8.shape[2]
    j = np.arange(w, dtype=np.float64)
    pattern = (delta * np.sin(2 * np.pi * j * f / w)).astype(np.float32)  # varies along width only
    # uint32 + float32 -> float64, exactly as BackdoorBench does (keeps results bit-identical)
    out = imgs_uint8.astype(np.uint32) + pattern[None, None, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- ReFool
_KERNEL_CACHE = {}


def _gen_kernel(kern_len=100, nsig=1):
    key = (kern_len, nsig)
    if key not in _KERNEL_CACHE:
        interval = (2 * nsig + 1.0) / kern_len
        x = np.linspace(-nsig - interval / 2.0, nsig + interval / 2.0, kern_len + 1)
        kern1d = np.diff(st.norm.cdf(x))
        kernel_raw = np.sqrt(np.outer(kern1d, kern1d))
        kernel = kernel_raw / kernel_raw.sum()
        _KERNEL_CACHE[key] = kernel / kernel.max()
    return _KERNEL_CACHE[key]


def refool_blend(img_t, img_r, max_image_size=32, ghost_rate=0.49, alpha_t=0.4,
                 offset=(0, 0), sigma=-1.0, ghost_alpha=-1.0):
    """Line-for-line port of BackdoorBench's blend_images (returns only the blended image)."""
    t = np.float32(img_t) / 255.0
    r = np.float32(img_r) / 255.0
    h, w, _ = t.shape
    scale_ratio = float(max(h, w)) / float(max_image_size)
    w, h = (max_image_size, int(round(h / scale_ratio))) if w > h else (int(round(w / scale_ratio)), max_image_size)
    t = cv2.resize(t, (w, h), cv2.INTER_CUBIC)
    r = cv2.resize(r, (w, h), cv2.INTER_CUBIC)

    if alpha_t < 0:
        alpha_t = 1.0 - random.uniform(0.05, 0.45)

    if random.random() < ghost_rate:
        t = np.power(t, 2.2)
        r = np.power(r, 2.2)
        if offset[0] == 0 and offset[1] == 0:
            offset = (random.randint(3, 8), random.randint(3, 8))
        r_1 = np.pad(r, ((0, offset[0]), (0, offset[1]), (0, 0)), "constant", constant_values=0)
        r_2 = np.pad(r, ((offset[0], 0), (offset[1], 0), (0, 0)), "constant", constant_values=(0, 0))
        if ghost_alpha < 0:
            ghost_alpha = abs(round(random.random()) - random.uniform(0.15, 0.5))
        ghost_r = r_1 * ghost_alpha + r_2 * (1 - ghost_alpha)
        ghost_r = cv2.resize(ghost_r[offset[0]:-offset[0], offset[1]:-offset[1], :], (w, h), cv2.INTER_CUBIC)
        reflection_mask = ghost_r * (1 - alpha_t)
        blended = reflection_mask + t * alpha_t
        blended = np.clip(np.power(blended, 1 / 2.2), 0, 1)
        return np.uint8(blended * 255)

    if sigma < 0:
        sigma = random.uniform(1, 5)
    t = np.power(t, 2.2)
    r = np.power(r, 2.2)
    sz = int(2 * np.ceil(2 * sigma) + 1)
    r_blur = cv2.GaussianBlur(r, (sz, sz), sigma, sigma, 0)
    blend = r_blur + t
    att = 1.08 + np.random.random() / 10.0
    for i in range(3):
        maski = blend[:, :, i] > 1
        mean_i = max(1.0, np.sum(blend[:, :, i] * maski) / (maski.sum() + 1e-6))
        r_blur[:, :, i] = r_blur[:, :, i] - (mean_i - 1) * att
    r_blur[r_blur >= 1] = 1
    r_blur[r_blur <= 0] = 0
    h, w = r_blur.shape[:2]
    new_w = np.random.randint(0, max_image_size - w - 10) if w < max_image_size - 10 else 0
    new_h = np.random.randint(0, max_image_size - h - 10) if h < max_image_size - 10 else 0
    g_mask = _gen_kernel(max_image_size, 3)
    g_mask = np.dstack((g_mask, g_mask, g_mask))
    alpha_r = g_mask[new_h:new_h + h, new_w:new_w + w, :] * (1.0 - alpha_t / 2.0)
    r_blur_mask = np.multiply(r_blur, alpha_r)
    blend = r_blur_mask + t * alpha_t
    blend = np.clip(np.power(blend, 1 / 2.2), 0, 1)
    return np.uint8(blend * 255)


def load_reflections(folder, size=32):
    """BackdoorBench resizes each R_adv image to the dataset size before blending."""
    out = []
    for name in sorted(os.listdir(folder)):
        if name.lower().endswith((".jpg", ".jpeg", ".png")):
            with Image.open(os.path.join(folder, name)) as im:
                out.append(np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR)))
    assert out, f"no reflection images found in {folder}"
    return out


def refool_poison(imgs_uint8, reflections, alpha_t=0.4, ghost_rate=0.49):
    """Each image gets a randomly chosen reflection (as in BackdoorBench)."""
    out = np.empty_like(imgs_uint8)
    idx = np.random.randint(0, len(reflections), size=len(imgs_uint8))
    for n in range(len(imgs_uint8)):
        out[n] = refool_blend(imgs_uint8[n], reflections[idx[n]], max_image_size=imgs_uint8.shape[1],
                              ghost_rate=ghost_rate, alpha_t=alpha_t)
    return out


# --------------------------------------------------------------------------- WaNet
class WaNet:
    """Warping trigger. Inputs to warp()/noise_warp() are float tensors in [0,1], shape (B,3,H,W)."""

    def __init__(self, size=32, k=4, s=0.5, grid_rescale=1.0, device="cpu", seed=0):
        g = torch.Generator().manual_seed(seed)
        ins = torch.rand(1, 2, k, k, generator=g) * 2 - 1
        ins = ins / torch.mean(torch.abs(ins))
        noise_grid = F.interpolate(ins, size=size, mode="bicubic", align_corners=True).permute(0, 2, 3, 1)
        a = torch.linspace(-1, 1, steps=size)
        x, y = torch.meshgrid(a, a, indexing="ij")
        identity_grid = torch.stack((y, x), 2)[None]
        grid = (identity_grid + s * noise_grid / size) * grid_rescale
        self.grid = torch.clamp(grid, -1, 1).to(device)
        self.size = size

    def warp(self, x):
        return F.grid_sample(x, self.grid.expand(x.shape[0], -1, -1, -1).to(x.dtype), align_corners=True)

    def noise_warp(self, x):
        """'Cross'/noise mode: backdoor warp + small random jitter, label is kept (teaches the model
        that only the exact warp is the trigger)."""
        ins = torch.rand(x.shape[0], self.size, self.size, 2, device=x.device) * 2 - 1
        grid2 = torch.clamp(self.grid.expand(x.shape[0], -1, -1, -1) + ins / self.size, -1, 1)
        return F.grid_sample(x, grid2.to(x.dtype), align_corners=True)
