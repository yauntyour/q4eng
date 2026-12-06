#!/usr/bin/env python3
"""Streaming PyTorch reference for Qwen4-35B-A3B (dense short-context path).

Loads weights lazily from the FP8 safetensors shards (never the whole model),
implements the forward pass transcribed from transformers' modeling_qwen4_moe.py,
and prints top-k logits plus optional per-layer dumps for cross-checking the
C++ engine.

Short-context simplifications (validated by construction):
  * sequence length <= 2048  -> dense causal attention is equivalent to the
    indexer's top-512-groups selection (all complete groups are selected).
  * GDN is evaluated with the recurrent formulation in float32.
"""
import argparse
import json
import math
import os
import struct
import sys

import numpy as np
import torch

torch.set_num_threads(max(1, os.cpu_count() or 4))

EOS_ID = 248044


def wrap64(x: int) -> int:
    x &= (1 << 64) - 1
    return x - (1 << 64) if x >= (1 << 63) else x


def _fp8_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for v in range(256):
        s = v >> 7
        e = (v >> 3) & 0xF
        m = v & 7
        if e == 0:
            val = (m / 8.0) * (2.0 ** -6)
        elif e == 15 and m == 7:
            val = np.nan
        else:
            val = (1.0 + m / 8.0) * (2.0 ** (e - 7))
        lut[v] = -val if s else val
    return lut


FP8_LUT = _fp8_lut()


class Store:
    """Header-driven, mmap-backed tensor access (numpy views, decode on demand)."""

    NPDT = {
        "BF16": np.uint16,
        "F16": np.float16,
        "F32": np.float32,
        "I64": np.int64,
        "I32": np.int32,
        "U8": np.uint8,
        "F8_E4M3": np.uint8,
        "F8_E5M2": np.uint8,
    }

    def __init__(self, model_dir: str):
        self.dir = model_dir
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
            self.config = json.load(f)
        with open(os.path.join(model_dir, "model.safetensors.index.json"), encoding="utf-8") as f:
            index = json.load(f)["weight_map"]
        self.files = {}
        self.tensors = {}
        for name, fname in index.items():
            if fname not in self.files:
                path = os.path.join(model_dir, fname)
                mm = np.memmap(path, dtype=np.uint8, mode="r")
                hlen = struct.unpack("<Q", mm[:8].tobytes())[0]
                header = json.loads(bytes(mm[8:8 + hlen]).decode())
                self.files[fname] = (mm, 8 + hlen, header)
            mm, base, header = self.files[fname]
            h = header[name]
            off0 = h["data_offsets"][0]
            self.tensors[name] = (fname, base + off0, h["dtype"], tuple(h["shape"]),
                                  h["data_offsets"][1] - off0)

    def raw(self, name: str) -> np.ndarray:
        fname, off, dtype, shape, nbytes = self.tensors[name]
        mm = self.files[fname][0]
        return mm[off:off + nbytes]

    def get(self, name: str) -> torch.Tensor:
        """Decode to float32 (except integer buffers kept as int64)."""
        fname, off, dtype, shape, nbytes = self.tensors[name]
        mm = self.files[fname][0]
        if dtype == "F32":
            return torch.from_numpy(np.array(mm[off:off + nbytes]).view(np.float32).reshape(shape))
        if dtype == "BF16":
            u16 = np.array(mm[off:off + nbytes]).view(np.uint16)
            f32 = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
            return torch.from_numpy(np.array(f32))
        if dtype == "F8_E4M3":
            dec = FP8_LUT[np.array(mm[off:off + nbytes])].reshape(shape)
            return torch.from_numpy(dec)
        if dtype == "I64":
            return torch.from_numpy(np.array(mm[off:off + nbytes]).view(np.int64).reshape(shape))
        if dtype == "I32":
            return torch.from_numpy(np.array(mm[off:off + nbytes]).view(np.int32).reshape(shape))
        raise ValueError(f"unsupported dtype {dtype} for {name}")

    def get_scalar_bf16(self, name: str) -> float:
        raw = np.array(self.raw(name)).view(np.uint16)[0]
        u = np.array([np.uint32(raw) << 16], dtype=np.uint32)
        return float(u.view(np.float32)[0])

    def dequant_fp8(self, weight_name: str, scale_name: str) -> torch.Tensor:
        w = self.get(weight_name)
        scale = self.get(scale_name).float()
        if scale.numel() == 1:
            return w * scale
        n, k = w.shape
        sn, sk = scale.shape
        s = scale.repeat_interleave((n + sn - 1) // sn, 0)[:n]
        s = s.repeat_interleave((k + sk - 1) // sk, 1)[:, :k]
        return w * s

    def fp8_linear_weight(self, prefix: str) -> torch.Tensor:
        return self.dequant_fp8(prefix + ".weight", prefix + ".weight_scale_inv")


class Ngram:
    def __init__(self, store: Store):
        tcfg = store.config["text_config"]
        self.ngram_size = tcfg["ngram_size"]
        self.heads_per_ngram = tcfg["heads_per_ngram"]
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.context_len = self.ngram_size - 1
        p = "model.language_model.layers.1.ple.ple_embedding."
        self.mult = store.get(p + "layer_multipliers").tolist()
        self.vocab = store.get(p + "ngram_heads_vocab_sizes").tolist()
        self.offsets = store.get(p + "ngram_heads_offsets").tolist()
        self.scale = store.get_scalar_bf16(p + "ngram_embedding.weight_scale")
        self.shards = []
        k = 0
        while f"{p}ngram_embedding.shard_{k}.weight" in store.tensors:
            self.shards.append(f"{p}ngram_embedding.shard_{k}.weight")
            k += 1
        self.rows_per_shard = store.tensors[self.shards[0]][3][0]
        self.total_rows = self.rows_per_shard * len(self.shards)

    def indices(self, ids, history=(EOS_ID, EOS_ID), base_pos=0, eos_pos=-1):
        out = []
        last_eos = eos_pos
        for i, tok in enumerate(ids):
            pos = base_pos + i
            seg = last_eos + 1
            shifted = []
            for sh in range(self.ngram_size):
                if pos - sh >= seg:
                    j = i - sh
                    shifted.append(ids[j] if j >= 0 else history[len(history) + j])
                else:
                    shifted.append(EOS_ID)
            row = []
            for ngram in range(2, self.ngram_size + 1):
                start = (ngram - 2) * self.heads_per_ngram
                mixed = 0
                for pp in range(ngram):
                    mixed = wrap64(mixed ^ wrap64(shifted[pp] * self.mult[pp]))
                for j in range(self.heads_per_ngram):
                    h = start + j
                    row.append(mixed % self.vocab[h] + self.offsets[h])
            out.append(row)
            if tok == EOS_ID:
                last_eos = pos
        return out

    def rows_to_emb(self, store: Store, rows) -> torch.Tensor:
        """rows: [S,16] global row ids -> [S,16,128] float32 (dequantized)."""
        flat = np.asarray(rows, dtype=np.int64).reshape(-1)
        out = np.empty((flat.size, 128), dtype=np.float32)
        shard_of = flat // self.rows_per_shard
        local = flat % self.rows_per_shard
        for s in np.unique(shard_of):
            mask = shard_of == s
            data = np.array(store.raw(self.shards[int(s)])).reshape(-1, 128)
            out[mask] = FP8_LUT[data[local[mask]]]
        out *= self.scale
        return torch.from_numpy(out.reshape(len(rows), self.ngram_heads, 128))


def rms_norm(x, w, eps, group=None):
    xf = x.float()
    if group is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group)
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if group is not None:
        out = out.flatten(-2)
    return out * (1.0 + w.float())


def rms_norm_gated(x, gate, w, eps, act="sigmoid"):
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    normed = xf * torch.rsqrt(var + eps)
    normed = w.float() * normed
    g = torch.sigmoid(gate.float()) if act == "sigmoid" else torch.nn.functional.silu(gate.float())
    return normed * g


def rope_cos_sin(positions, dim=64, theta=1e7):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freqs = torch.tensor(positions, dtype=torch.float32)[:, None] * inv[None, :]
    cos = freqs.cos()
    sin = freqs.sin()
    return torch.cat([cos, cos], dim=-1), torch.cat([sin, sin], dim=-1)


def apply_rope(x, cos, sin):
    """x: [H,S,256]; rotate first 64 dims with half-split pairing."""
    rot = x[..., :64]
    x1, x2 = rot[..., :32], rot[..., 32:64]
    rotated = torch.cat([-x2, x1], dim=-1)
    c = cos.unsqueeze(0) if cos.dim() == 2 else cos
    s = sin.unsqueeze(0) if sin.dim() == 2 else sin
    out = rot * c + rotated * s
    return torch.cat([out, x[..., 64:]], dim=-1)


class Layer:
    def __init__(self, store: Store, ngram: Ngram, cfg, idx: int):
        self.s = store
        self.cfg = cfg
        self.ng = ngram
        self.idx = idx
        self.p = f"model.language_model.layers.{idx}."
        self.kind = cfg["layer_types"][idx]
        self.eps = cfg["rms_norm_eps"]
        self.hidden = cfg["hidden_size"]
        self.hc = cfg["hc_count"]
        self.has_ple = (idx + 1) in cfg["ple_layer_ids"]

    def lin(self, x, name, scale_name=None):
        w = self.s.get(self.p + name + ".weight")
        return x @ w.T

    def hyper_mix(self, x, prefix):
        s = self.s
        hn = rms_norm(x, s.get(self.p + prefix + ".hc_norm.weight"), self.eps, self.hidden)
        down = hn @ s.get(self.p + prefix + ".input_mix_weight_down.weight").T
        mix = torch.nn.functional.silu(down / self.hc)
        mix = torch.sigmoid(mix @ s.get(self.p + prefix + ".input_mix_weight_up.weight").T)
        if os.environ.get("REF_DUMP_HYPER") and self.idx == 0 and prefix.startswith("attn"):
            dd = os.environ["REF_DUMP_HYPER"]
            np.save(os.path.join(dd, "L0_hn.npy"), hn.detach().numpy().astype(np.float32))
            np.save(os.path.join(dd, "L0_lr.npy"),
                    torch.nn.functional.silu(down / self.hc).detach().numpy().astype(np.float32))
            np.save(os.path.join(dd, "L0_mixup.npy"), mix.detach().numpy().astype(np.float32))
        mixed = (mix.view(x.shape[0], self.hc, self.hidden) * hn.view(x.shape[0], self.hc, self.hidden)).mean(dim=1)
        if prefix.endswith("hyper_connection"):
            inj = 2 * torch.sigmoid(hn @ s.get(self.p + prefix + ".block_inject_weight.weight").T / self.hc)
            return mixed, x, inj
        return mixed

    # ---- attention ----
    def gdn(self, x):
        s, p, eps = self.s, self.p, self.eps
        S = x.shape[0]
        qkv = x @ s.get(p + "linear_attn.in_proj_qkv.weight").T
        z = (x @ s.get(p + "linear_attn.in_proj_z.weight").T).view(S, 32, 128)
        b = x @ s.get(p + "linear_attn.in_proj_b.weight").T
        a = x @ s.get(p + "linear_attn.in_proj_a.weight").T
        w = s.get(p + "linear_attn.conv1d.weight").float().view(8192, 4)
        conv_in = qkv.T.unsqueeze(0)
        padded = torch.nn.functional.pad(conv_in, (3, 0))
        conv_out = torch.nn.functional.conv1d(padded, w.view(8192, 1, 4), groups=8192)[:, :, :S]
        mixed = torch.nn.functional.silu(conv_out[0]).T
        q, k, v = torch.split(mixed, [2048, 2048, 4096], dim=-1)
        q = q.view(S, 16, 128)
        k = k.view(S, 16, 128)
        v = v.view(S, 32, 128)
        beta = torch.sigmoid(b)
        a_log = s.get(p + "linear_attn.A_log").float()
        dt_bias = s.get(p + "linear_attn.dt_bias").float()
        g = -a_log.exp() * torch.nn.functional.softplus(a + dt_bias)
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        q = q * (128 ** -0.5)
        q = q.repeat_interleave(2, dim=1)
        k = k.repeat_interleave(2, dim=1)
        state = torch.zeros(32, 128, 128)
        outs = []
        for t in range(S):
            state = state * g[t].exp()[:, None, None]
            kv = torch.einsum("hkv,hk->hv", state, k[t])
            delta = (v[t] - kv) * beta[t][:, None]
            state = state + k[t].unsqueeze(-1) * delta.unsqueeze(-2)
            outs.append(torch.einsum("hkv,hk->hv", state, q[t]))
        o = torch.stack(outs, 0)
        norm_w = s.get(p + "linear_attn.norm.weight").float()
        o = rms_norm_gated(o, z, norm_w, eps, "sigmoid").reshape(S, 4096)
        return o @ s.get(p + "linear_attn.out_proj.weight").T

    def full_attn(self, x, cos, sin):
        s, p = self.s, self.p
        S = x.shape[0]
        qg = x @ s.get(p + "self_attn.q_proj.weight").T
        qg = qg.view(S, 16, 512)
        q, gate = qg[..., :256], qg[..., 256:]
        q = rms_norm(q, s.get(p + "self_attn.q_norm.weight"), self.eps)
        k = (x @ s.get(p + "self_attn.k_proj.weight").T).view(S, 2, 256)
        k = rms_norm(k, s.get(p + "self_attn.k_norm.weight"), self.eps)
        v = (x @ s.get(p + "self_attn.v_proj.weight").T).view(S, 2, 256)
        q = apply_rope(q.transpose(0, 1), cos, sin)
        k = apply_rope(k.transpose(0, 1), cos, sin)
        kk = k.repeat_interleave(8, dim=0)
        vv = v.transpose(0, 1).repeat_interleave(8, dim=0)
        scores = torch.einsum("hsd,htd->hst", q, kk) / math.sqrt(256)
        mask = torch.triu(torch.ones(S, S, dtype=torch.bool), 1)
        scores = scores.masked_fill(mask[None], float("-inf"))
        probs = torch.softmax(scores.float(), dim=-1)
        out = torch.einsum("hst,htd->hsd", probs, vv)
        out = out.transpose(0, 1).reshape(S, 4096) * torch.sigmoid(gate.reshape(S, 4096))
        return out @ s.get(p + "self_attn.o_proj.weight").T

    def moe(self, x, dump=None):
        s, p = self.s, self.p
        n_exp = self.cfg["num_experts"]
        top_k = self.cfg["num_experts_per_tok"]
        logits = x @ s.get(p + "mlp.gate.weight").T
        probs = torch.softmax(logits.float(), -1)
        vals, idxs = torch.topk(probs, top_k, dim=-1)
        vals = vals / vals.sum(-1, keepdim=True)
        out = torch.zeros_like(x)
        for t in range(x.shape[0]):
            acc = torch.zeros(x.shape[1])
            for j in range(top_k):
                e = int(idxs[t, j])
                pre = f"{p}mlp.experts.{e}."
                wg = s.fp8_linear_weight(pre + "gate_proj")
                wu = s.fp8_linear_weight(pre + "up_proj")
                wd = s.fp8_linear_weight(pre + "down_proj")
                h = torch.nn.functional.silu(wg @ x[t]) * (wu @ x[t])
                acc += float(vals[t, j]) * (wd @ h)
            out[t] = acc
        # shared expert
        sg = x @ s.get(p + "mlp.shared_expert.gate_proj.weight").T
        su = x @ s.get(p + "mlp.shared_expert.up_proj.weight").T
        sh = (torch.nn.functional.silu(sg) * su) @ s.get(p + "mlp.shared_expert.down_proj.weight").T
        sh = sh * torch.sigmoid(x @ s.get(p + "mlp.shared_expert_gate.weight").T)
        if dump is not None and self.idx == 0:
            dump["L0_router"] = torch.softmax(logits.float(), -1).detach().numpy()
            dump["L0_moe_shared"] = sh.detach().numpy()
            dump["L0_moe_experts"] = out.detach().numpy()
        return out + sh

    def ple(self, h, ids, hist, base_pos, eos_pos):
        s, p, eps = self.s, self.p, self.eps
        S = h.shape[0]
        rows = self.ng.indices(ids, hist, base_pos, eos_pos)
        emb = self.ng.rows_to_emb(s, rows).reshape(S, 2048)
        key = emb @ s.get(p + "ple.key_proj.weight").T
        val = emb @ s.get(p + "ple.value_proj.weight").T
        key_n = rms_norm(key, s.get(p + "ple.norm_key.weight"), eps, 2048).view(S, self.hc, 2048)
        q_n = rms_norm(h, s.get(p + "ple.norm_query.weight"), eps, 2048).view(S, self.hc, 2048)
        gate = (key_n * q_n).sum(-1, keepdim=True) / math.sqrt(2048)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = torch.sigmoid(gate) * val.unsqueeze(1)
        gv = gated.reshape(S, self.hc * 2048)
        normed = rms_norm(gv, s.get(p + "ple.norm_conv.weight"), eps, 2048)
        w = s.get(p + "ple.conv1d.weight").float().view(8192, 4)
        padded = torch.nn.functional.pad(normed.T.unsqueeze(0), (9, 0))
        conv = torch.nn.functional.conv1d(padded, w.view(8192, 1, 4), groups=8192, dilation=3)[0][:, :S]
        conv = torch.nn.functional.silu(conv).T
        return gv + conv

    def forward(self, h, ids, hist, base_pos, eos_pos, cos, sin, dump=None):
        S = h.shape[0]
        if self.has_ple:
            h = h + self.ple(h, ids, hist, base_pos, eos_pos)
        mixed, hyper, inj = self.hyper_mix(h, "attn_hyper_connection")
        if dump is not None:
            dump["L0_mixed_attn"] = mixed.detach().numpy()
        if self.kind == "linear_attention":
            block = self.gdn(mixed)
        else:
            block = self.full_attn(mixed, cos, sin)
        if dump is not None:
            dump["L0_block_attn"] = block.detach().numpy()
        h = hyper + (block.unsqueeze(1) * inj.unsqueeze(-1)).reshape(S, self.hc * self.hidden)
        if dump is not None:
            dump["L0_h_after_attn"] = h.detach().numpy()
        mixed, hyper, inj = self.hyper_mix(h, "mlp_hyper_connection")
        if dump is not None:
            dump["L0_mixed_mlp"] = mixed.detach().numpy()
        block = self.moe(mixed, dump=dump)
        if dump is not None:
            dump["L0_block_moe"] = block.detach().numpy()
        h = hyper + (block.unsqueeze(1) * inj.unsqueeze(-1)).reshape(S, self.hc * self.hidden)
        return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", default="The capital of France is")
    ap.add_argument("--ids", default="")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--max-new", type=int, default=0)
    ap.add_argument("--dump-npy", default="")
    ap.add_argument("--dump-layers", default="")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--ngram-probe", default="")
    args = ap.parse_args()

    store = Store(args.model)
    cfg = store.config["text_config"]
    ngram = Ngram(store)

    if args.ngram_probe:
        spec = json.loads(args.ngram_probe)
        rows = ngram.indices(spec["tokens"], tuple(spec.get("history", [EOS_ID, EOS_ID])),
                             spec.get("base_pos", 0), spec.get("eos_pos", -1))
        print(json.dumps({"rows": rows}))
        return

    if args.ids:
        ids = [int(x) for x in args.ids.split(",") if x != ""]
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer-compat", "tokenizer.json"))
        ids = tok.encode(args.text, add_special_tokens=False).ids
    if len(ids) > 2048:
        sys.exit("reference supports short contexts only (<=2048)")

    S = len(ids)
    print(f"tokens: {ids}")
    positions = list(range(S))
    cos, sin = rope_cos_sin(positions)
    # cos/sin for attention are [S,64]; apply_rope broadcasts on head dim

    emb = store.get("model.language_model.embed_tokens.weight")
    h = emb[torch.tensor(ids)].float()
    h = h.repeat(1, cfg["hc_count"])

    n_layers = args.layers if args.layers is not None else cfg["num_hidden_layers"]
    if args.dump_layers:
        os.makedirs(args.dump_layers, exist_ok=True)
    dumps = []
    for i in range(n_layers):
        layer = Layer(store, ngram, cfg, i)
        dump = {} if (args.dump_layers and i == 0) else None
        h = layer.forward(h, ids, [EOS_ID, EOS_ID], 0, -1, cos, sin, dump=dump)
        if args.dump_layers:
            if dump:
                for k, v in dump.items():
                    np.save(os.path.join(args.dump_layers, k + ".npy"), v.astype(np.float32))
            np.save(os.path.join(args.dump_layers, f"layer_{i:02d}.npy"),
                    h.detach().numpy().astype(np.float32))
        dumps.append((h.float().mean().item(), h.float().std().item()))
        if (i + 1) % 4 == 0 or i == n_layers - 1:
            print(f"layer {i:2d}: mean={dumps[-1][0]:+.5f} std={dumps[-1][1]:.5f}")

    p = "model.language_model."
    hn = rms_norm(h, store.get(p + "hyper_connection_mixer.hc_norm.weight"), cfg["rms_norm_eps"], cfg["hidden_size"])
    down = hn @ store.get(p + "hyper_connection_mixer.input_mix_weight_down.weight").T
    mix = torch.nn.functional.silu(down / cfg["hc_count"])
    mix = torch.sigmoid(mix @ store.get(p + "hyper_connection_mixer.input_mix_weight_up.weight").T)
    hidden = (mix.view(S, cfg["hc_count"], cfg["hidden_size"]) *
              hn.view(S, cfg["hc_count"], cfg["hidden_size"])).mean(dim=1)

    lm = store.get("lm_head.weight")
    logits = hidden @ lm.T
    top = torch.topk(logits[-1], args.topk)
    print("top logits:", [(int(i), round(float(v), 4)) for v, i in zip(top.values, top.indices)])

    if args.dump_npy:
        os.makedirs(args.dump_npy, exist_ok=True)
        np.save(os.path.join(args.dump_npy, "logits.npy"), logits.detach().numpy().astype(np.float32))
        np.save(os.path.join(args.dump_npy, "hidden.npy"), hidden.detach().numpy().astype(np.float32))
        with open(os.path.join(args.dump_npy, "meta.json"), "w") as f:
            json.dump({"tokens": ids, "layers": n_layers,
                       "layer_stats": [{"mean": m, "std": s_} for m, s_ in dumps],
                       "top_ids": [int(i) for i in top.indices],
                       "top_values": [float(v) for v in top.values]}, f, indent=1)


if __name__ == "__main__":
    main()
