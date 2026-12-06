#!/usr/bin/env python3
"""Pack the FP8 checkpoint + int4 expert cache into the engine-native Q4E format.

Q4E layout (single directory):
  meta.json     : format tag, tensor table (name -> file/offset/dtype/shape), experts meta
  core.bin      : all non-expert, non-ngram tensors.
                  Linear 2D weights are INT8 (per-256-block symmetric) with a
                  companion "<name>#scale" F32 tensor; everything else stays BF16/I64.
  ngram.bin     : concatenation of the 128 PLE ngram shard tensors (row-major, 128B/row)
  experts.bin   : the int4 row-pair packed expert blob (stride 1,576,960)
  config.json / tokenizer-compat/ : copied for self-containment

INT8 quantization: scale = max|w|/127 per 256-element block along K, q in [-127,127].
"""
import argparse
import json
import os
import shutil
import struct
import sys

import numpy as np

BLOCK = 256
ALIGN = 64
EXPERTS_STRIDE = 1576960


class Store:
    def __init__(self, model_dir):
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

    def meta(self, name):
        fname = self.index[name]
        mm, base, header = self.shard(fname)
        h = header[name]
        return mm, base + h["data_offsets"][0], h

    def raw(self, name):
        mm, off, h = self.meta(name)
        n = h["data_offsets"][1] - h["data_offsets"][0]
        return np.array(mm[off:off + n])

    def bf16(self, name):
        mm, off, h = self.meta(name)
        n = h["data_offsets"][1] - h["data_offsets"][0]
        u16 = np.array(mm[off:off + n]).view(np.uint16)
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(h["shape"])

    def f32(self, name):
        mm, off, h = self.meta(name)
        n = h["data_offsets"][1] - h["data_offsets"][0]
        return np.array(mm[off:off + n]).view(np.float32).reshape(h["shape"])


def bf16_bits(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    u = a.view(np.uint32)
    lsb = (u >> 16) & 1
    u = u + 0x7FFF + lsb
    return (u >> 16).astype(np.uint16).reshape(-1)


def quant_i8(w: np.ndarray):
    # per-output-channel (per-row) symmetric int8: scale = max|row|/127
    n, k = w.shape
    amax = np.abs(w).max(axis=1)
    scale = np.maximum(amax / 127.0, 1e-8).astype(np.float32)
    q = np.rint(w / scale[:, None]).clip(-127, 127).astype(np.int8)
    return q, scale.reshape(n, 1)


def is_linear(name: str, shape) -> bool:
    if len(shape) != 2:
        return False
    if "embed_tokens" in name:
        return False
    if "pos_embed" in name:
        return False
    if name.startswith("mtp"):
        return False
    if ".experts." in name or "ngram_embedding" in name:
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--int4", required=True, help="int4 expert blob")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    store = Store(args.model)
    experts_meta = {"file": "experts.bin", "stride": EXPERTS_STRIDE, "count": 10240}

    # ---- core.bin ----
    core_path = os.path.join(args.out, "core.bin")
    tensors = {}
    with open(core_path, "wb") as fout:
        def put(name, dtype, shape, payload, extra=None, scales=None):
            off = fout.tell()
            off = (off + ALIGN - 1) // ALIGN * ALIGN
            fout.seek(off)
            fout.write(payload)
            entry = {"file": "core.bin", "offset": off, "nbytes": len(payload),
                     "dtype": dtype, "shape": list(shape)}
            if extra:
                entry.update(extra)
            tensors[name] = entry
            if scales is not None:
                soff = (fout.tell() + ALIGN - 1) // ALIGN * ALIGN
                fout.seek(soff)
                fout.write(scales.tobytes())
                tensors[name + "#scale"] = {"file": "core.bin", "offset": soff,
                                            "nbytes": scales.nbytes, "dtype": "F32",
                                            "shape": list(scales.shape)}

        names = [n for n in store.index if not n.startswith("mtp")]
        n_q8 = n_bf16 = 0
        for name in sorted(names):
            mm, off, h = store.meta(name)
            shape = h["shape"]
            if "ngram_embedding.shard" in name:
                continue  # handled via ngram.bin
            if ".experts." in name:
                continue  # handled via experts.bin
            if is_linear(name, shape):
                w = store.bf16(name)
                q, sc = quant_i8(w)
                put(name, "I8", shape, q.tobytes(), {"block": BLOCK}, scales=sc)
                n_q8 += 1
            elif h["dtype"] == "BF16":
                w = store.bf16(name)
                put(name, "BF16", shape, bf16_bits(w).tobytes())
                n_bf16 += 1
            elif h["dtype"] == "F32":
                a = store.f32(name)
                put(name, "F32", shape, a.astype(np.float32).tobytes())
            elif h["dtype"] == "I64":
                a = store.raw(name)
                put(name, "I64", shape, a.tobytes())
            else:
                raise ValueError(f"unexpected dtype {h['dtype']} for {name}")
        print(f"core: {n_q8} int8 tensors, {n_bf16} bf16 tensors", flush=True)

    # ---- ngram.bin (128 shards concatenated; rows are globally contiguous) ----
    ngram_path = os.path.join(args.out, "ngram.bin")
    rows_total = 0
    shard_rows = []
    with open(ngram_path, "wb") as fout:
        for k in range(128):
            name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{k}.weight"
            raw = store.raw(name)
            h = store.headers[store.index[name]][name]
            rows = h["shape"][0]
            shard_rows.append(rows)
            off = fout.tell()
            fout.write(raw.tobytes())
            tensors[f"__ngram_shard_{k}"] = {"file": "ngram.bin", "offset": off,
                                             "nbytes": rows * 128, "dtype": "F8_E4M3",
                                             "shape": [rows, 128]}
            rows_total += rows
    if rows_total != 160003584:
        sys.exit(f"unexpected ngram rows {rows_total}")
    print(f"ngram: {rows_total} rows, {rows_total*128/1e9:.2f} GB", flush=True)

    # ---- experts.bin (hardlink or copy) ----
    dst = os.path.join(args.out, "experts.bin")
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(args.int4, dst)
        print("experts: hardlinked", flush=True)
    except OSError:
        shutil.copyfile(args.int4, dst)
        print("experts: copied", flush=True)

    # ---- copies: config / tokenizer / generation ----
    shutil.copyfile(os.path.join(args.model, "config.json"), os.path.join(args.out, "config.json"))
    for fn in ("generation_config.json", "tokenizer_config.json"):
        src = os.path.join(args.model, fn)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(args.out, fn))
    for sub in ("tokenizer-compat",):
        s = os.path.join(args.model, sub)
        if os.path.isdir(s):
            d = os.path.join(args.out, sub)
            if os.path.isdir(d):
                shutil.rmtree(d)
            shutil.copytree(s, d)
    if os.path.exists(os.path.join(args.model, "tiktoken.model")):
        shutil.copyfile(os.path.join(args.model, "tiktoken.model"),
                        os.path.join(args.out, "tiktoken.model"))

    meta = {"format": "q4e-1", "quant": {"linear": "int8-per-row"},
            "tensors": tensors, "experts": experts_meta, "ngram_rows": rows_total}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f)
    total = sum(e["nbytes"] for e in tensors.values()) + os.path.getsize(dst) if os.path.exists(dst) else 0
    print(f"meta written: {len(tensors)} tensors; core.bin {os.path.getsize(core_path)/1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
