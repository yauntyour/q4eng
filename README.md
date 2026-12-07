# q4eng — Qwen4-35B-A3B inference engine

A from-scratch C++17/CUDA inference engine for **Qwen4-35B-A3B** (Qwen4 MoE,
40 layers, 35B total / 3B active), targeting consumer hardware: 16 GB VRAM,
32 GB system RAM. Includes an OpenAI-compatible Chat Completions server with
tool calls, reasoning split, streaming and KV-prefix reuse.

> **Weights:** [Yauntyours/Qwen4-35B-A3B-Q4E](https://huggingface.co/Yauntyours/Qwen4-35B-A3B-Q4E)
> (engine-native Q4E format, Apache-2.0, derived from
> [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8))

## Highlights

- **Q4E weight format** (`meta.json` + `core.bin` + `experts.bin` + `ngram.bin`):
  - linear weights INT8 per-row (256-block symmetric) → W8A16 GEMV decode,
    W8A8 native INT8 tensor-core prefill (cuBLAS `COMPUTE_32I` + scale epilogue);
  - MoE experts INT4, streamed from disk through a VRAM LRU (default 8 GB);
  - PLE n-gram table kept as FP8 rows (128 B/token row), paged on demand;
  - BF16 embeddings / norms / conv / vision tower, 3.3 GB core resident.
- **Optional NVFP4 experts** (`experts_nvfp4.bin`, `--expert-nvfp4` /
  `expert_source: "nvfp4"`): E2M1 + per-16 UE4M3 block scales + FP32 global,
  native FP4 tensor-core prefill (`mma.sync` block-scale, sm_120a) with FP4
  activations, W4A16 decode GEMV, and a dequant→BF16 fallback
  (`Q4_NVFP4_NOMMA=1` or non-120a builds). Weights via
  `tools/quantize_experts_nvfp4.py` from the upstream FP8 checkpoint.
- **Hybrid architecture**: 40 layers = 10 × (3 × Gated DeltaNet + 1 × full
  attention), MoE 256 routed + 1 shared expert (top-8), hyper-connections,
  PLE n-gram injection at layer 1, 27-layer vision tower.
- **KV prefix reuse**: immutable full-context snapshots (KV + GDN/conv state +
  logits) keyed by exact token prefix, true-LRU with a pinned system/tools
  head, auto-sized budget (`context × 20 KB + 67 MB`, +12.5% headroom) and a
  built-in TTL reaper (`prefix_cache_ttl_sec`, default 900 s).
- **Fused decode kernels**: MoE gate/up merge, grouped down, fused accumulate
  (per-layer launches 20 → 4).
- **Built-in tokenizer**: header-only BPE that loads `tokenizer.json` directly —
  the exact Qwen pre-tokenizer regex plus byte-level merges, batch-equivalent to
  the HF `tokenizers` output on 21k regression/fuzz cases. No Python, no daemon.

Measured on an RTX 5060 Ti 16 GB (sm_120) with 8 GB expert cache:

| Workload | Result |
|---|---|
| Decode | 29.8 tok/s (fused MoE, INT4 experts) |
| Prefill | ~750 tok/s (2,793-token prompt, 3.7 s) |
| Prefix reuse | 41-token hit: 38 → 76 tok/s effective prefill |
| Image prompt | 256-token image prefill ≈ 4.5 s |

Design notes, numerical comparisons and the optimization log live in
[docs/engine-plan.md](docs/engine-plan.md).

## Requirements

- Windows 10/11 x64 (MSVC build; the server uses Winsock via standalone Asio)
- Visual Studio 2026 (v145 toolset) + CUDA 13.x with an `sm_120a`-capable nvcc
  (native NVFP4 tensor cores need `compute_120a`; the default build targets it,
  and other architectures still build with the NVFP4 dequant fallback)
- CMake ≥ 3.20
- GPU with ≥ 16 GB VRAM recommended; 32 GB system RAM

Other GPU architectures work by setting `CMAKE_CUDA_ARCHITECTURES`
accordingly (e.g. `89` for Ada, `90` for Hopper).

## Quick start

```bash
git clone https://github.com/yauntyour/q4eng
cd q4eng

# 1. Download the Q4E weights (38 GB) into ./weights
hf download Yauntyours/Qwen4-35B-A3B-Q4E --local-dir weights

# 2. Configure and build
cmake --preset vs2026          # edit CUDA paths in CMakePresets.json if needed
cmake --build --preset release --target q4serve --target q4chat
cmake --build --preset release --target q4info

# 3. Run the OpenAI-compatible server from the repository root
./build/Release/q4serve.exe
```

`servic.cpp` is fetched automatically from
https://github.com/yauntyour/servic.cpp when no local checkout is provided.
To use a local one, pass `-DQSERV_SERVIC_DIR=/path/to/servic.cpp`.

A working CUDA toolchain override looks like:

```bash
cmake -S . -B build -G "Visual Studio 18 2026" -A x64 \
  -DCMAKE_CUDA_COMPILER="<cuda>/bin/nvcc.exe" \
  -DCUDAToolkit_ROOT="<cuda>" -DQSERV_CUDA_DIR="<cuda>" \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --config Release --target q4serve
```

## Server

`q4serve` reads `<exeDir>/config.json` (written with defaults on first run) and
exposes:

- `POST /v1/chat/completions` — OpenAI Chat Completions, streaming and
  non-streaming, `tools` / `tool_calls` (Qwen4 `<tool_call>` protocol),
  `reasoning_content` split from `<think>`, image `data:` URLs,
  `reasoning_effort` / `chat_template_kwargs.reasoning_effort`
- `GET /v1/models`, `GET /health`, `GET /v1/metrics`

Key `config.json` fields:

```jsonc
{
  "model": {
    "dir": "weights",            // Q4E directory
    "context": 131072,
    "expert_cache_gb": 8,
    "prefill_chunk": 2048,
    "expert_source": "int4"
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8080,
    "queue_size": 64,
    "prefix_cache_mb": -1,       // -1 = auto (context × 20KB + 67MB, +12.5%), 0 = off
    "prefix_cache_ttl_sec": 900  // idle snapshots are released after this TTL
  }
}
```

Generation is serialized through one worker (single GPU / single KV state);
HTTP and SSE handling are concurrent.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}],
       "max_tokens":64,"stream":true}'
```

## Command line

```bash
q4chat --model weights --chat          # interactive chat
q4chat --model weights --text "..."    # single completion
q4chat --model weights --prefix-test   # snapshot restore + 1 decode must be bit-identical
q4chat --model weights --text "..." --expert-nvfp4   # NVFP4 experts (needs experts_nvfp4.bin)
q4chat --model weights --tokenizer FILE
q4info --model weights                 # introspect Q4E metadata

# Build experts_nvfp4.bin from the upstream FP8 checkpoint (once; ~18 GB output)
python tools/quantize_experts_nvfp4.py --model /path/to/Qwen4-35B-A3B-FP8 \
  --out weights/experts_nvfp4.bin

# BPB comparison int4 vs nvfp4 (teacher-forced, same harness)
q4eval --model weights --corpus eval.txt --expert-source int4 --json-out int4.json
q4eval --model weights --corpus eval.txt --expert-source nvfp4 --json-out nvfp4.json
```

## Repository layout

```
src/engine/     CUDA kernels, GDN, attention, MoE LRU, vision tower, snapshots
src/server/     q4serve (OpenAI-compatible HTTP/SSE server)
src/cli/        q4chat
src/tools/      q4info
src/tokenizer/  header-only Qwen BPE tokenizer (tokenizer.json)
third_party/    standalone Asio, nlohmann/json, stb, boost-compat shim
tools/          Q4E packer, INT4 expert quantizer, reference scripts
docs/           design notes + upstream qwen4_moe architecture sources
```

## Weights and licensing

- This repository (code): **Apache License 2.0** (see [LICENSE](LICENSE)).
- Q4E weights: **Apache License 2.0**, same as upstream
  [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  (Qwen Team, Alibaba Cloud). The Q4E files are a quantized derivative of the
  official FP8 checkpoint; see the
  [model card](https://huggingface.co/Yauntyours/Qwen4-35B-A3B-Q4E) for file
  layout and checksums.
- Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Q4E weights are **not** loadable by `transformers`; they require this engine.
