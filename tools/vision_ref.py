#!/usr/bin/env python3
"""Reference implementation of the Qwen4 vision tower (matches engine preprocessing)."""
import argparse
import math
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from reference_forward import Store  # noqa: E402

torch.set_num_threads(max(1, os.cpu_count() or 4))


def smart_resize(h, w, factor=32, min_pixels=65536, max_pixels=1048576):
    hb = max(factor, round(h / factor) * factor)
    wb = max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb = max(factor, int(h / beta / factor) * factor)
        wb = max(factor, int(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb = max(factor, math.ceil(h * beta / factor) * factor)
        wb = max(factor, math.ceil(w * beta / factor) * factor)
    return hb, wb


def bilinear_resize(img, dh, dw):
    """img: [h,w,3] float. align_corners=True, matches the engine."""
    sh, sw, _ = img.shape
    ys = np.linspace(0, sh - 1, dh) if dh > 1 else np.zeros(dh)
    xs = np.linspace(0, sw - 1, dw) if dw > 1 else np.zeros(dw)
    y0 = np.floor(ys).astype(int)
    y1 = np.minimum(y0 + 1, sh - 1)
    x0 = np.floor(xs).astype(int)
    x1 = np.minimum(x0 + 1, sw - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    v00 = img[y0][:, x0]
    v01 = img[y0][:, x1]
    v10 = img[y1][:, x0]
    v11 = img[y1][:, x1]
    return (v00 + (v01 - v00) * wx) * (1 - wy) + (v10 + (v11 - v10) * wx) * wy


def preprocess(path):
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    h, w, _ = img.shape
    hb, wb = smart_resize(h, w)
    img = bilinear_resize(img, hb, wb)
    hp, wp = hb // 16, wb // 16
    P = hp * wp
    W2 = wp // 2
    pat = np.empty((P, 3 * 2 * 16 * 16), dtype=np.float32)
    vh = np.empty(P, dtype=np.int64)
    vw = np.empty(P, dtype=np.int64)
    idx = np.empty((P, 4), dtype=np.int64)
    wgt = np.empty((P, 4), dtype=np.float32)
    side = 48
    for p in range(P):
        b = p // 4
        dy, dx = (p % 4) // 2, (p % 4) % 2
        row = (b // W2) * 2 + dy
        col = (b % W2) * 2 + dx
        patch = img[row * 16:(row + 1) * 16, col * 16:(col + 1) * 16, :]  # [16,16,3]
        pv = np.repeat(patch[None], 2, axis=0)  # T=2 duplicate
        pv = pv.transpose(3, 0, 1, 2)  # C,T,H,W
        pat[p] = pv.reshape(-1)
        vh[p], vw[p] = row, col
        sy = row * (side - 1) / (hp - 1) if hp > 1 else 0.0
        sx = col * (side - 1) / (wp - 1) if wp > 1 else 0.0
        y0 = int(math.floor(sy)); y1 = min(y0 + 1, side - 1); wy = sy - y0
        x0 = int(math.floor(sx)); x1 = min(x0 + 1, side - 1); wx = sx - x0
        idx[p] = [y0 * side + x0, y0 * side + x1, y1 * side + x0, y1 * side + x1]
        wgt[p] = [(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx]
    return pat, vh, vw, idx, wgt, hp, wp


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat([-x2, x1], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    store = Store(args.model)
    pat, vh, vw, idx, wgt, hp, wp = preprocess(args.image)
    P = pat.shape[0]
    N = P // 4
    outdir0 = os.environ.get("VREF_DUMP")
    if outdir0:
        np.save(os.path.join(outdir0, "vpatches.npy"), pat)
    x = torch.from_numpy(pat)
    W = store.get("model.visual.patch_embed.proj.weight").float().reshape(1152, -1)
    b = store.get("model.visual.patch_embed.proj.bias").float()
    h = x @ W.T + b
    table = store.get("model.visual.pos_embed.weight").float()
    ii = torch.from_numpy(idx)
    ww = torch.from_numpy(wgt)
    pos = (table[ii] * ww[:, :, None]).sum(1)
    h = h + pos
    outdir = os.environ.get("VREF_DUMP")
    if outdir:
        np.save(os.path.join(outdir, "vinput.npy"), h.detach().numpy().astype(np.float32))

    # axial 2D rope
    theta = 10000.0
    inv = 1.0 / (theta ** (torch.arange(0, 36, 2, dtype=torch.float32) / 36))  # 18
    def rope(q):
        hf = torch.from_numpy(vh).float()[:, None] * inv[None]
        wf = torch.from_numpy(vw).float()[:, None] * inv[None]
        f = torch.cat([hf, wf], -1)  # [P,36]
        f = torch.cat([f, f], -1)    # [P,72]
        cos, sin = f.cos(), f.sin()
        return q * cos[:, None] + rotate_half(q) * sin[:, None]

    for i in range(27):
        p = f"model.visual.blocks.{i}."
        ln1w = store.get(p + "norm1.weight").float()
        ln1b = store.get(p + "norm1.bias").float()
        ln2w = store.get(p + "norm2.weight").float()
        ln2b = store.get(p + "norm2.bias").float()
        def ln(x, w, bb):
            m = x.mean(-1, keepdim=True)
            v = x.var(-1, unbiased=False, keepdim=True)
            return (x - m) / torch.sqrt(v + 1e-6) * w + bb
        y = ln(h, ln1w, ln1b)
        qkv = y @ store.get(p + "attn.qkv.weight").float().T + store.get(p + "attn.qkv.bias").float()
        qkv = qkv.reshape(P, 3, 16, 72)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q, k = rope(q), rope(k)
        scores = torch.einsum("phd,thd->pht", q, k) / math.sqrt(72.0)
        attn = torch.softmax(scores.float(), dim=-1)
        o = torch.einsum("pht,thd->phd", attn, v).reshape(P, 1152)
        o = o @ store.get(p + "attn.proj.weight").float().T + store.get(p + "attn.proj.bias").float()
        h = h + o
        y = ln(h, ln2w, ln2b)
        y = y @ store.get(p + "mlp.linear_fc1.weight").float().T + store.get(p + "mlp.linear_fc1.bias").float()
        y = torch.nn.functional.gelu(y, approximate="tanh")
        y = y @ store.get(p + "mlp.linear_fc2.weight").float().T + store.get(p + "mlp.linear_fc2.bias").float()
        h = h + y
        outdir = os.environ.get("VREF_DUMP")
        if outdir:
            np.save(os.path.join(outdir, f"vblock_{i:02d}.npy"), h.detach().numpy().astype(np.float32))
        if (i + 1) % 9 == 0:
            print(f"block {i}: mean={h.mean():.4f} std={h.std():.4f}", flush=True)

    mw = store.get("model.visual.merger.norm.weight").float()
    mb = store.get("model.visual.merger.norm.bias").float()
    m = h.mean(-1, keepdim=True)
    v = h.var(-1, unbiased=False, keepdim=True)
    h = (h - m) / torch.sqrt(v + 1e-6) * mw + mb
    h = h.reshape(N, 4608)
    h = h @ store.get("model.visual.merger.linear_fc1.weight").float().T + store.get("model.visual.merger.linear_fc1.bias").float()
    h = torch.nn.functional.gelu(h)
    h = h @ store.get("model.visual.merger.linear_fc2.weight").float().T + store.get("model.visual.merger.linear_fc2.bias").float()
    np.save(args.out, h.detach().numpy().astype(np.float32))
    print("features", h.shape, "std", float(h.std()))


if __name__ == "__main__":
    main()
