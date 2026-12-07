#!/usr/bin/env python3
"""Pack the upstream FP8 checkpoint's routed experts into experts_fp8.bin.

Weights are copied as-is (F8_E4M3, row-major) -- no requantization, so the FP8
arm stays independent of the INT4 derived cache. Per-expert blob (stride
3,149,824 bytes, 4096-aligned), matching ExpertCache mode 0:

    [gate 1MB][up 1MB][down 1MB][gate_s 64f32][up_s 64f32][down_s 64f32][pad]

weight_scale_inv [N/128, K/128] f32 is flattened row-major, which is the
scale[(n>>7)*(K>>7) + (k>>7)] indexing used by the engine's fp8 kernels.
Source: Qwen/Qwen4-35B-A3B-FP8 (tensor prefix model.language_model.layers.*).
"""
import argparse
import json
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

PROJ_BYTES = 1 << 20  # 512 * 2048 F8_E4M3
SCALES_OFF = 3 * PROJ_BYTES
SCALES_BYTES = 3 * 64 * 4
STRIDE = (SCALES_OFF + SCALES_BYTES + 4095) // 4096 * 4096
LAYERS = 40
EXPERTS = 256
COUNT = LAYERS * EXPERTS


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

    def raw(self, name):
        fname = self.index[name]
        mm, base, header = self.shard(fname)
        h = header[name]
        assert h["dtype"] == "F8_E4M3", (name, h["dtype"])
        return mm[base + h["data_offsets"][0]: base + h["data_offsets"][1]]

    def get(self, name):
        fname = self.index[name]
        mm, base, header = self.shard(fname)
        h = header[name]
        off0 = base + h["data_offsets"][0]
        n = h["data_offsets"][1] - h["data_offsets"][0]
        if h["dtype"] == "F32":
            return np.array(mm[off0:off0 + n]).view(np.float32).reshape(h["shape"])
        raise ValueError(h["dtype"])


def fp8_expert_blob(store: Store, exp_global: int) -> bytes:
    layer, e = divmod(exp_global, EXPERTS)
    p = f"model.language_model.layers.{layer}.mlp.experts.{e}."
    chunks = []
    scales = []
    for proj in ("gate_proj", "up_proj", "down_proj"):
        w = bytes(store.raw(p + proj + ".weight"))
        s = np.ascontiguousarray(store.get(p + proj + ".weight_scale_inv"), dtype=np.float32)
        assert len(w) == PROJ_BYTES, (proj, len(w))
        assert s.size == 64, (proj, s.shape)
        chunks.append(w)
        scales.append(s.tobytes())
    blob = b"".join(chunks) + b"".join(scales)
    assert len(blob) <= STRIDE
    return blob + bytes(STRIDE - len(blob))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="upstream FP8 snapshot dir (Qwen4-35B-A3B-FP8)")
    ap.add_argument("--out", required=True, help="output experts_fp8.bin path")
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
                "stride": STRIDE,
                "count": COUNT,
                "proj_bytes": PROJ_BYTES,
                "scales_offset": SCALES_OFF,
                "scales_per_proj": 64,
                "source": os.path.abspath(args.model),
                "layout": "layer-major expert-major; gate/up/down raw F8_E4M3; 3x64 f32 scales",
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
                blobs = list(ex.map(lambda gi: fp8_expert_blob(store, gi), gis, chunksize=4))
            fout.seek(c0 * STRIDE)
            fout.write(b"".join(blobs))
            done += n
            el = time.time() - t0
            print(f"{done}/{args.count} experts, {el:.0f}s, {done / el:.1f}/s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
