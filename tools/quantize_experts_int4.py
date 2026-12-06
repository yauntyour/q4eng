#!/usr/bin/env python3
"""Offline FP8 -> INT4 (blockwise, row-pair packed) requantization of routed experts.

Output layout per expert (stride = 1,576,960 bytes, 4096-aligned):
    [gate_pack 512KB][up_pack 512KB][down_pack 512KB][gate_s 64f32][up_s 64f32][down_s 64f32][pad]

Packing: for each 128x128 block, scale4 = amax/7; q in [-7,7].
Byte at [row_pair rp][k] = q(2rp,k) | q(2rp+1,k) << 4  (4-bit two's complement nibbles).
"""
import argparse
import json
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import threading

import numpy as np

PROJ_BYTES = 512 * 1024
SCALES_OFF = 3 * PROJ_BYTES
SCALES_BYTES = 3 * 64 * 4
STRIDE = (SCALES_OFF + SCALES_BYTES + 4095) // 4096 * 4096
LAYERS = 40
EXPERTS = 256
COUNT = LAYERS * EXPERTS


def fp8_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for v in range(256):
        s = v >> 7
        e = (v >> 3) & 0xF
        m = v & 7
        if e == 0:
            val = (m / 8.0) * (2.0 ** -6)
        elif e == 15 and m == 7:
            val = 0.0  # NaN encoding: matches the engine's dequant
        else:
            val = (1.0 + m / 8.0) * (2.0 ** (e - 7))
        lut[v] = -val if s else val
    return lut


LUT = fp8_lut()
_write_lock = threading.Lock()
OUT_MM = None


class Store:
    def __init__(self, model_dir: str):
        self.dir = model_dir
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
            self.config = json.load(f)
        with open(os.path.join(model_dir, "model.safetensors.index.json"), encoding="utf-8") as f:
            self.index = json.load(f)["weight_map"]
        self.mm = {}
        self.base = {}
        self.headers = {}

    def shard(self, fname):
        if fname not in self.mm:
            path = os.path.join(self.dir, fname)
            f = open(path, "rb")
            mm = np.memmap(f, dtype=np.uint8, mode="r")
            hlen = struct.unpack("<Q", mm[:8].tobytes())[0]
            header = json.loads(bytes(mm[8:8 + hlen]).decode())
            self.mm[fname] = mm
            self.base[fname] = 8 + hlen
            self.headers[fname] = header
            f.close()
        return self.mm[fname], self.base[fname], self.headers[fname]

    def raw(self, name):
        fname = self.index[name]
        mm, base, header = self.shard(fname)
        h = header[name]
        return mm[base + h["data_offsets"][0]: base + h["data_offsets"][1]]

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
        if h["dtype"] == "BF16":
            u16 = np.array(mm[off0:off0 + n]).view(np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(h["shape"])
        raise ValueError(h["dtype"])


def quant_blocks(fp8: np.ndarray, sinv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (packed [N/2,K] uint8, scales [nb0*nb1] float32)."""
    n, k = fp8.shape
    nb0, nb1 = sinv.shape
    w = LUT[fp8].reshape(nb0, 128, nb1, 128)
    s = np.maximum(sinv, 1e-30).astype(np.float32)
    wb = w * s[:, None, :, None]
    amax = np.abs(wb).max(axis=(1, 3))
    scale4 = np.maximum(amax / 7.0, 1e-8).astype(np.float32)
    q = np.rint(wb / scale4[:, None, :, None]).clip(-7, 7).astype(np.int8).reshape(n, k)
    q0 = q[0::2].astype(np.uint8) & 0xF
    q1 = q[1::2].astype(np.uint8) & 0xF
    packed = (q0 | (q1 << 4)).astype(np.uint8)
    return packed, scale4.reshape(-1)


def quant_expert_blob(store: Store, exp_global: int) -> bytes:
    layer = exp_global // EXPERTS
    e = exp_global % EXPERTS
    p = f"model.language_model.layers.{layer}.mlp.experts.{e}."
    chunks = []
    scales = []
    for proj in ("gate_proj", "up_proj", "down_proj"):
        w = store.get(p + proj + ".weight")
        s = store.get(p + proj + ".weight_scale_inv")
        packed, sc = quant_blocks(w, s)
        chunks.append(packed)
        scales.append(sc)
    blob = b"".join(c.tobytes() for c in chunks) + b"".join(s.astype(np.float32).tobytes() for s in scales)
    assert len(blob) <= STRIDE
    return blob + bytes(STRIDE - len(blob))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--count", type=int, default=COUNT)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if not os.path.exists(args.out) or os.path.getsize(args.out) != COUNT * STRIDE:
        with open(args.out, "wb") as fh:
            fh.truncate(COUNT * STRIDE)
    global OUT_MM
    OUT_MM = np.memmap(args.out, dtype=np.uint8, mode="r+", shape=(COUNT * STRIDE,))
    meta = {
        "stride": STRIDE,
        "count": COUNT,
        "proj_bytes": PROJ_BYTES,
        "scales_offset": SCALES_OFF,
        "scales_per_proj": 64,
        "layout": "layer-major expert-major; gate/up/down packs; 3x64 f32 scales",
    }
    with open(args.out + ".json", "w") as f:
        json.dump(meta, f, indent=1)

    store = Store(args.model)
    t0 = time.time()
    CHUNK = 512
    done = 0
    with open(args.out, "r+b", buffering=0) as fout:
        for c0 in range(args.first, args.first + args.count, CHUNK):
            n = min(CHUNK, args.first + args.count - c0)
            gis = list(range(c0, c0 + n))
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                blobs = list(ex.map(lambda gi: quant_expert_blob(store, gi), gis, chunksize=4))
            fout.seek(c0 * STRIDE)
            fout.write(b"".join(blobs))
            done += n
            el = time.time() - t0
            print(f"{done}/{args.count} experts, {el:.0f}s, {done/el:.1f}/s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
