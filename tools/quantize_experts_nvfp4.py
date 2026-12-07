#!/usr/bin/env python3
"""Offline FP8 -> NVFP4 quantization of routed experts for the Q4E engine.

Blob layout per expert (stride 1,773,568 bytes, 4096-aligned, ExpertCache mode 3):
    [gate 512KB][up 512KB][down 512KB][gate_s 64KB][up_s 64KB][down_s 64KB][3 f32 globals][pad]

NVFP4: E2M1 values, 2 consecutive K per byte (even k in the low nibble), one UE4M3
block scale per 16 k-elements, one FP32 per-tensor global scale.  Two-level
scaling: s0 = amax/(6*448); block scale = amax_block/(6*s0) clipped to [0,448];
q = w / (s0 * block_scale) rounded to the nearest E2M1 value.

Source: Qwen/Qwen4-35B-A3B-FP8 (dequantized with weight_scale_inv per 128x128 block).
The engine reads scales as row-major [N][K/16] bytes and the global scale as f32.
"""
import argparse
import json
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

PROJ_BYTES = 512 * 1024  # 512*2048/2 (fp4 nibbles)
SCALES_BYTES = 3 * 64 * 1024  # [N][K/16] u8, 512*128 == 2048*32
SCALES_OFF = 3 * PROJ_BYTES
GLOBALS_OFF = SCALES_OFF + SCALES_BYTES
STRIDE = (GLOBALS_OFF + 3 * 4 + 4095) // 4096 * 4096
LAYERS = 40
EXPERTS = 256
COUNT = LAYERS * EXPERTS
PROJS = (("gate_proj", 512, 2048), ("up_proj", 512, 2048), ("down_proj", 2048, 512))


def fp8_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for v in range(256):
        s = v >> 7
        e = (v >> 3) & 0xF
        m = v & 7
        if e == 0:
            val = (m / 8.0) * (2.0 ** -6)
        elif e == 15 and m == 7:
            val = 0.0
        else:
            val = (1.0 + m / 8.0) * (2.0 ** (e - 7))
        lut[v] = -val if s else val
    return lut


LUT = fp8_lut()

# E2M1 magnitudes and rounding boundaries (midpoints between neighbors).
E2M1_TABLE = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E2M1_BOUNDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def e4m3_encode(x: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    return t.to(torch.float8_e4m3fn).view(torch.uint8).numpy()


def e4m3_decode(b: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(b, dtype=np.uint8)).view(torch.float8_e4m3fn)
    return t.float().numpy()


def quant_nvfp4(w: np.ndarray):
    """w [N,K] f32 -> (packs [N,K/2] u8, scales [N,K/16] u8, global f32)."""
    n, k = w.shape
    wb = w.reshape(n, k // 16, 16)
    amax = float(np.abs(w).max())
    s0 = max(amax / (6.0 * 448.0), 1e-30)
    bmax = np.abs(wb).max(axis=2)
    sb = np.clip(bmax / (6.0 * s0), 0.0, 448.0).astype(np.float32)
    sb8 = e4m3_encode(sb)
    sbq = e4m3_decode(sb8).astype(np.float32)
    q = np.zeros_like(wb, dtype=np.float32)
    nz = sbq > 0
    q[nz] = wb[nz] / (s0 * sbq[nz][:, None])
    sign = (q < 0).astype(np.uint8)
    mag = np.abs(q)
    code = np.searchsorted(E2M1_BOUNDS, mag.astype(np.float32), side="left").astype(np.uint8)
    nib = code | (sign << 3)
    nib = nib.reshape(n, k)
    packs = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
    return packs, sb8.astype(np.uint8), np.float32(s0)


class Store:
    def __init__(self, model_dir: str):
        self.dir = model_dir
        with open(os.path.join(model_dir, "model.safetensors.index.json"), encoding="utf-8") as f:
            self.index = json.load(f)["weight_map"]
        self.mm = {}
        self.base = {}
        self.headers = {}

    def shard(self, fname):
        if fname not in self.mm:
            path = os.path.join(self.dir, fname)
            with open(path, "rb") as f:
                mm = np.memmap(f, dtype=np.uint8, mode="r")
            hlen = struct.unpack("<Q", mm[:8].tobytes())[0]
            header = json.loads(bytes(mm[8:8 + hlen]).decode())
            self.mm[fname] = mm
            self.base[fname] = 8 + hlen
            self.headers[fname] = header
        return self.mm[fname], self.base[fname], self.headers[fname]

    def get(self, name):
        fname = self.index[name]
        mm, base, header = self.shard(fname)
        h = header[name]
        off0 = base + h["data_offsets"][0]
        n = h["data_offsets"][1] - h["data_offsets"][0]
        if h["dtype"] == "F8_E4M3":
            return np.array(mm[off0:off0 + n]).reshape(h["shape"])
        if h["dtype"] == "F32":
            return np.array(mm[off0:off0 + n]).view(np.float32).reshape(h["shape"])
        raise ValueError(h["dtype"])


def expert_blob_from_weights(weights):
    """weights: list of (packs, scales, global) per projection (gate/up/down)."""
    packs = b"".join(w[0].tobytes() for w in weights)
    scales = b"".join(w[1].tobytes() for w in weights)
    globs = b"".join(struct.pack("<f", float(w[2])) for w in weights)
    blob = packs + scales + globs
    assert len(blob) <= STRIDE, len(blob)
    return blob + bytes(STRIDE - len(blob))


def nvfp4_expert_blob(store: Store, gi: int) -> bytes:
    layer, e = divmod(gi, EXPERTS)
    p = f"model.language_model.layers.{layer}.mlp.experts.{e}."
    weights = []
    for proj, n, k in PROJS:
        fp8 = store.get(p + proj + ".weight")            # [N,K] F8
        sinv = store.get(p + proj + ".weight_scale_inv")  # [N/128,K/128] f32
        nb0, nb1 = sinv.shape
        w = LUT[fp8].reshape(nb0, 128, nb1, 128) * np.maximum(sinv, 1e-30)[:, None, :, None]
        weights.append(quant_nvfp4(w.reshape(n, k).astype(np.float32)))
    return expert_blob_from_weights(weights)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="upstream FP8 snapshot dir")
    ap.add_argument("--out", required=True, help="output experts_nvfp4.bin path")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--count", type=int, default=COUNT)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if not os.path.exists(args.out) or os.path.getsize(args.out) != COUNT * STRIDE:
        with open(args.out, "wb") as fh:
            fh.truncate(COUNT * STRIDE)
    with open(args.out + ".json", "w") as f:
        json.dump(
            {
                "format": "nvfp4-experts-1",
                "stride": STRIDE,
                "count": COUNT,
                "proj_bytes": PROJ_BYTES,
                "scales_offset": SCALES_OFF,
                "scales_per_proj": 64 * 1024,
                "globals_offset": GLOBALS_OFF,
                "source": os.path.abspath(args.model),
                "layout": "layer-major expert-major; gate/up/down NVFP4 packs; "
                          "[N][K/16] ue4m3 scales; 3 f32 globals",
            },
            f,
            indent=1,
        )

    store = Store(args.model)
    t0 = time.time()
    CHUNK = 512
    done = 0
    with open(args.out, "r+b", buffering=0) as fout:
        for c0 in range(args.first, args.first + args.count, CHUNK):
            n = min(CHUNK, args.first + args.count - c0)
            gis = list(range(c0, c0 + n))
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                blobs = list(ex.map(lambda gi: nvfp4_expert_blob(store, gi), gis, chunksize=4))
            fout.seek(c0 * STRIDE)
            fout.write(b"".join(blobs))
            done += n
            el = time.time() - t0
            print(f"{done}/{args.count} experts, {el:.0f}s, {done / el:.1f}/s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
