# Qwen4-35B-A3B 专用推理引擎 —— 架构分析与实施方案

> 目标环境：**RTX 5060 Ti 16GB VRAM（sm_120, PCIe 5.0 ×8）+ 32GB RAM + NVMe SSD**
> 基础库：TensorN（纯头文件 C++17 张量库，CUDA/cuBLAS 后端）
> 参考工程：`D:\Developments\CXX\CXX-Model-Inference`（Qwen3.5 / AstrAI 引擎实现）
> 权重：`Qwen/Qwen4-35B-A3B-FP8`（官方 FP8 版本，60.17GB，55 个文件）
> 日期：2026-12-06

---

## 0. 结论摘要

| 项目 | 结果 |
|---|---|
| 权重下载 | 60.17GB 正在下载（HF 直连多连接断点续传，约 11MB/s，预计 1.5h） |
| 模型本质 | 35B 总参 / 3B 激活的混合线性注意力 + 稀疏注意力 MoE，**外加 20B n-gram 查表参数**（不在计算图上） |
| 关键洞察 1 | **n-gram 表每 token 只需 16 行 × 128B 随机查表**，天然适合"磁盘按需加载"，启动不读、闲时不读 |
| 关键洞察 2 | MoE 路由专家 32.2GB（逐专家独立存储，1MB 粒度），天然适合按专家流式加载 + VRAM LRU 缓存 |
| 关键洞察 3 | 其余"核心权重"只有 **5.65GB BF16**，可全部常驻 VRAM；16GB 显存在扣除 KV/工作区后仍有 **~6.5–8GB 给专家缓存** |
| 预期性能 | decode **25–45 tok/s**（8K 上下文、缓存热）；prefill 1K ~0.3–0.7k tok/s（冷启动受 NVMe 限制） |
| FP8 计算 | **已在 sm_120 实测通过**：自定义 `mma.sync m16n8k32 e4m3` 正确（max_err=0）且吞吐 **83 TFLOPS = BF16 的 2.0×**；cuBLAS 的 FP8 路径不可用（`CUBLAS_STATUS_NOT_SUPPORTED`），但自写内核完全可行，**不需要物化反量化** |
| 精度分层 | 专家/（可选）lm_head/KV cache 均以 FP8 存储并"原地"参与计算；KV cache 用 FP8 可把 128K 上下文从 2.56GB 降到 1.28GB |

---

## 1. 权重现状（已确认）

### 1.1 下载状态

- 目录：`D:\models\Qwen4-35B-A3B-FP8`（保持 HF 原始文件名，便于后续工具链直接复用）
- 55 个文件，共 **60.17GB**；后台 16 连接并行断点续传（`.part` 文件可恢复）
- 小文件（config/tokenizer/模板）已优先下载完成

### 1.2 文件布局（对引擎设计至关重要）

| 分片 | 内容 | 体积 |
|---|---|---|
| `model-00001..00011` | **n-gram 表**：128 个张量 `ngram_embedding.shard_0..127.weight`，按词表连续切分 | 20.48GB |
| `model-00012..00031` | **MoE 路由专家**：逐层、逐专家、逐投影独立张量 | ~31.4GB |
| `model-00031..00033` | 核心权重（GDN/注意力/共享专家/路由/hyper-connection/PLE 投影）+ MTP + Vision | ~8.2GB |

精确体积（来自 safetensors 头解析，非估算）：

| 组件 | dtype | 体积 | 说明 |
|---|---|---:|---|
| MoE 路由专家（40层×256个×3投影） | F8_E4M3 | **32.21 GB** | 每专家 3.15MB；尺度 `weight_scale_inv` F32 [4,16]/[16,4]，block [128,128] |
| n-gram 表（128 shard） | F8_E4M3 | **20.48 GB** | 160,003,584 行 × 128 维；单一 BF16 标量 scale |
| GDN 线性注意力 | BF16 | 2.023 GB | 30 层 |
| lm_head | BF16 | 1.017 GB | [248320, 2048]，未量化 |
| token embedding | BF16 | 1.017 GB | [248320, 2048] |
| MTP（1 层） | BF16+FP8 | 0.912 GB | 官方 transformers 实现直接忽略，默认不加载 |
| Vision（27 层 ViT） | BF16 | 0.893 GB | 多模态可选，默认不加载 |
| hyper-connection | BF16 | 0.686 GB | 40 层 × 2 模块 + 模型级 mixer |
| 全注意力 + indexer | BF16 | 0.571 GB | 10 层 |
| 路由 + 共享专家 | BF16 | 0.294 GB | 40 层 |
| PLE（含投影/卷积/范数） | BF16 | 0.042 GB | 1 层 |
| **总计** | | **60.16 GB** | |

> **核心权重（除专家 / n-gram / MTP / Vision）仅 5.65GB BF16**。这是 16GB 显存方案成立的前提。

---

## 2. 架构分析（基于官方 modeling_qwen4_moe.py）

### 2.1 总体结构

```
Qwen4MoeForConditionalGeneration
├── model.visual                 : 27 层 ViT（可选，本方案 Phase 3）
├── model.language_model
│   ├── embed_tokens             : 248320 × 2048 (BF16)
│   ├── 40 × DecoderLayer        : 10 × (3 × GatedDeltaNet + 1 × Qwen Sparse Attention)，每层后接 MoE
│   │   ├── [layer 1] PLE 层     : n-gram 查表 → 注入 4 路 hyper-connection 残差流
│   │   ├── attn_hyper_connection (低秩 256 门控混合)
│   │   ├── linear_attn | self_attn
│   │   ├── mlp_hyper_connection
│   │   └── mlp  = MoE(256 experts, top-8 + 1 shared)
│   ├── hyper_connection_mixer   : 4 × 2048 → 2048（模型出口）
│   └── lm_head                  : 2048 × 248320（不共享）
└── mtp                          : 1 层（投机解码用，v1 跳过）
```

### 2.2 逐层参数细节（全部已按 checkpoint 头部核实）

| 模块 | 形状 | dtype |
|---|---|---|
| **Gated DeltaNet**（30 层） | | |
| `in_proj_qkv` | [8192, 2048]（key 2048 + key 2048 + value 4096） | BF16 |
| `in_proj_z` | [4096, 2048] | BF16 |
| `in_proj_b` / `in_proj_a` | [32, 2048] | BF16 |
| `conv1d` | depthwise, kernel=4, 8192 通道, SiLU, 有 conv 状态 | BF16 |
| `A_log` / `dt_bias` | [32] / [32] | FP32 |
| `out_proj` | [2048, 4096] | BF16 |
| 注意 | 16 个 K 头 / 32 个 V 头，head_dim 128；Q/K 在核内做 L2 norm；β=sigmoid(b)；g=-exp(A)·softplus(a+dt_bias)；输出做 gated RMSNorm（sigmoid 门） | |
| **Qwen Sparse Attention**（10 层：3,7,11,…,39） | | |
| `q_proj` | [8192, 2048]（16 Q 头 × 256 + 16 gate × 256） | BF16 |
| `k_proj` / `v_proj` | [512, 2048]（2 KV 头 × 256） | BF16 |
| `o_proj` | [2048, 4096] | BF16 |
| `q_norm` / `k_norm` | [256]（整头 RMSNorm） | BF16 |
| `indexer.index_qk_proj` | [640, 2048]（4 Q 头 + 1 共享 K 头，各 128 维） | BF16 |
| 部分 RoPE | head_dim 256 中前 **64** 维；theta=10⁷；mRoPE interleaved [11,11,10]；NeoX 半配对 | |
| 稀疏预算 | indexer 对 **每 4 token 压缩成 1 个 key**，选 top-512 组 = **2048 token**，+ 未满组尾部（≤3 token） | |
| **MoE**（每层） | | |
| `mlp.gate` | [256, 2048]，softmax → top-8 → **重新归一化** | BF16 |
| `mlp.shared_expert` | gate/up [512, 2048] + down [2048, 512] | BF16 |
| `mlp.shared_expert_gate` | [1, 2048]，sigmoid 乘到共享专家输出 | BF16 |
| `mlp.experts.{i}` | gate/up [512, 2048]、down [2048, 512] | **FP8** |
| **Hyper-connection**（每层 2 个 + 模型级 1 个） | | |
| `hc_norm` | [8192]（按 2048 分组 RMSNorm） | BF16 |
| `input_mix_weight_down` | [256, 8192] | BF16 |
| `input_mix_weight_up` | [8192, 256] | BF16 |
| `block_inject_weight` | [4, 8192]，sigmoid×2 → 注入权重 | BF16 |
| 语义 | 残差流 = 4 路 × 2048 副本；低秩门控混合后送入子层，输出按 4 路权重注回 | |
| **PLE（layer 1）** | | |
| n-gram 表 | 16 头 × ~10M 词表 × 128 维（FP8，按 128 shard 存盘） | FP8 |
| `key_proj` | [8192, 2048] | BF16 |
| `value_proj` | [2048, 2048] | BF16 |
| `conv1d` | depthwise 8192 通道, kernel=4, dilation=3（状态长 9） | BF16 |
| `norm_key/query/conv` | [8192] 分组 RMSNorm | BF16 |
| 语义 | 每个位置查 8 个 bigram + 8 个 trigram 哈希头 → 拼接 2048 维 → 与 query 流做 sigmoid 门控 → 投影注入 4 路残差流 | |

### 2.3 n-gram 子系统的精确语义（磁盘加载设计依据）

- `ngram_size=3`（trigram），`context_len=2`；**16 个头** = 2 个 n-gram 阶数 × `heads_per_ngram=8`。
- 每头词表大小 = 第 (global_head_idx+1) 个 ≥10,000,000 的素数（略有差异，已存于 `ngram_heads_vocab_sizes` I64[16]）。
- 哈希：`mixed = XOR(tok[i] * multiplier[i])`（3 个 I64 乘子，checkpoint 内已存 `layer_multipliers`），`idx = mixed mod head_vocab_size + head_offset`。
- 每位置输出 16 × 128 维拼成 2048 维。
- **每 token 磁盘需求：16 行 × 128B = 2KB**；前缀 token 序列的长度变化只影响新位置的 16 次查表。
- 语义注意：EOS 会重置 n-gram 上下文（`_shift_right_ignore_eos`）；多轮对话每轮开头上下文为 EOS×2。

### 2.4 状态与缓存需求（batch=1）

| 状态 | 大小 |
|---|---|
| 全注意力 KV（10 层 × 2 头 × 256 维 × K/V） | **20KB / token**（BF16）：32K ctx=640MB，128K=2.56GB |
| indexer 压缩键（10 层 × 1 头 × 128 维，每 4 token 1 个） | 0.64KB / token：128K=82MB |
| GDN 递归状态（30 层 × 32 头 × 128 × 128, FP32） | **63MB**（常量） |
| GDN conv 状态（kernel 4） | ~1.5MB（常量） |
| PLE conv 状态（kernel 4, dilation 3） | 147KB（常量） |
| PLE 历史 token 状态 | 2 token id |

> 线性注意力让 30/40 层的内存与上下文无关——这是长上下文可行的关键。

---

## 3. 内存与带宽预算（16GB VRAM + 32GB RAM）

### 3.1 显存（可用约 14.5–15GB，Windows 桌面预留 ~1.3GB）

| 项目 | 预算 |
|---|---:|
| 核心权重常驻（BF16，见 §1.2） | 5.65 GB |
| KV @32K（BF16）+ indexer + GDN 状态 | 0.80 GB |
| 激活/工作区（prefill 2K、staging ring） | 0.50 GB |
| 专家 VRAM LRU 缓存 | **6.5–8.0 GB** |
| 合计 | ~14.5 GB |

- 专家缓存容量：8GB ≈ **2,600 个专家**（10,240 总数，25%），或 8 层完整专家集。
- **KV cache 自 M3 起默认 FP8 存储**（§4.9.4）：128K 上下文 2.56GB→1.28GB，直接转为专家缓存；M2 阶段先用 BF16 KV 便于对拍。
- 上下文-缓存权衡（FP8 KV）：32K ctx → 8.3GB 专家缓存；128K ctx → 7.0GB。

### 3.2 内存（31.1GiB）

| 项目 | 预算 |
|---|---:|
| OS + 桌面 | ~3.0 GB |
| 引擎（权重索引、tokenizer、staging） | 0.5 GB |
| n-gram 页缓存（显式 LRU，4KB 页） | 3.0 GB |
| 其余为 OS page cache（专家/权重文件热点页，自动） | ~18–20 GB |

> 不显式加载整表：n-gram 20.48GB 和专家 32.2GB 均只按需读页；page cache 自然形成主机侧二级缓存。

### 3.3 带宽模型（决策依据）

| 通路 | 实测/规格 |
|---|---|
| VRAM 带宽 | ~448 GB/s（GDDR7 128-bit） |
| PCIe | 5.0 ×8，理论 32GB/s，有效 ~25GB/s |
| NVMe（D: Yotta 954GB） | 顺序 ~5GB/s，随机 4KB 高队列 ~0.5–1M IOPS |

**每 token 权重流量（decode，batch=1）**

| 来源 | 全命中 VRAM | 说明 |
|---|---:|---|
| 核心 BF16 GEMV | 5.65 GB | 主要项：GDN 2.02 + lm_head 1.02 + hyperconn 0.68 |
| 路由专家 FP8（8/256） | 1.01 GB | 40 层 × 8 × 3.15MB；命中率 h 决定走 VRAM 还是 PCIe |
| n-gram | 0.002 GB | 16 行 |

**结论**：decode 瓶颈 = 核心 GEMV（~12.6ms @448GB/s）+ 专家未命中部分（(1-h)×1.01GB @25GB/s）+ 注意力/调度 ~3ms。
- h=80% → ~12.6 + 8 + 3 ≈ 24ms → **~40 tok/s**
- h=60% → ~12.6 + 16 + 3 ≈ 32ms → **~31 tok/s**
- 核心权重若做 W8A16（M4 可选项）→ 核心流量减半，上限可到 **60+ tok/s**

**Prefill**：一批 token 会激活几乎全部 256 个专家 → 每层 805MB，**每 pass 约 32GB** 专家流量（与 prompt 长度基本无关）。
- 冷启动（NVMe 5GB/s）→ ~6.5s；page cache 热（PCIe 25GB/s）→ ~1.3s
- M4 引入 **4-bit 专家派生缓存**（16GB，可全驻 RAM）→ 冷 3s / 热 0.65s

---

## 4. 引擎设计

### 4.1 总体架构

```
┌─────────────────────────────────────────────────────────────┐
│ CLI / chat 模板 / 采样器（top-k 20, top-p 0.95, T=1.0）       │
├─────────────────────────────────────────────────────────────┤
│ Qwen4Engine（调度：prefill 分块 → decode 循环 → KV 复用）      │
├──────────────┬──────────────┬──────────────┬────────────────┤
│ 核心权重驻留   │ 专家分页器     │ n-gram 分页器  │ KV/状态管理     │
│ 5.65GB VRAM  │ FP8 + LRU    │ 行/页 + LRU   │ 稀疏 KV + GDN   │
├──────────────┴──────────────┴──────────────┴────────────────┤
│ CUDA 内核层（TensorN 扩展）：GEMV/GEMM/RoPE/GDN/QSA/PLE/...   │
├─────────────────────────────────────────────────────────────┤
│ TensorN：CudaTensor / cuBLAS(BF16) / 流与内存池 / 文件 I/O    │
└─────────────────────────────────────────────────────────────┘
```

### 4.2 权重三级分层

| 层 | 内容 | 策略 |
|---|---|---|
| **常驻 VRAM（5.65GB）** | embed、lm_head、GDN、注意力+indexer、共享专家、router、hyperconn、PLE 投影 | 启动时一次性加载，全程常驻 |
| **按专家流式（FP8 32.2GB）** | 路由专家 | 1MB 粒度预读；VRAM LRU（6.5–8GB）+ OS page cache 二级；M4 可选 4-bit 派生缓存 16GB 驻 RAM |
| **纯磁盘查表（20.5GB）** | n-gram 表 | 行级（128B）随机查表，4KB 页缓存 3GB，**永不整表加载** |

### 4.3 n-gram 磁盘加载子系统（用户重点需求）

**原则：只读被查的行；读写量 = 语义所需，不做任何预热式批量扫描。**

1. **启动**：只解析 safetensors 头（每 shard <1MB），建立静态映射
   `row → (shard_file, data_offset + (row % rows_per_shard)*128B)`，加载 3 个 I64 乘子与 16 头 offsets/sizes（<1KB）。
2. **运行时查表**（CPU 侧，O(1)/位置）：
   - 维护最近 2 个 token（EOS 重置）；
   - 每位置算 16 个头索引：bigram 8 个 + trigram 8 个；
   - 按 (shard, 4KB 页) 分组去重排序 → 批量 `preadv`（QD≥32，异步）；
   - FP8 行 × 标量 scale → BF16，`cudaMemcpyAsync` 上传（decode 仅 2KB/步）。
3. **缓存**：主机侧 4KB 页 LRU（3GB ≈ 786K 页）；命中直接拼接；未命中批量补页。**不使用 O_DIRECT**，让 OS page cache 再兜一层。
4. **量化开销**：decode 每步 16 行（理论 16 次 4KB 读，热态 0 IO）；prefill 1K 冷态 ≤64MB，通常远低于此（页共享 + 重复 n-gram）。
5. **规避大读写**：不 mmap 整个 20.5GB（避免地址空间/预读放大）；不创建任何临时文件；页缓存命中率与 IO 字节计入统计接口，便于回归测试。

> 与官方语义对齐点：哈希乘子/词表素数/offset 全部来自 checkpoint 内存储张量，不靠重算（避免 Python/Torch 整数语义差异）。

### 4.4 MoE 专家分页子系统

1. **寻址**：checkpoint 已按专家独立存张量，直接 `(layer, expert, proj) → (file, offset, 3.15MB)`；一次 `preadv` 读 3 个投影（合并到一块 staging），一次 H2D。
2. **VRAM LRU**：按专家粒度（3.15MB）淘汰；命中率统计、层内亲和（同层专家倾向复用）。
3. **预取**：
   - decode：路由结果产生后立即异步 H2D（与同层其余算子串行无法重叠，靠 LRU 命中率兜底）；
   - prefill：按专家排序 token → 逐专家 GEMM，双缓冲（compute expert i ∥ load expert i+1），IO 完全隐藏。
4. **确定性**：专家未命中时读盘，不改变数值；提供 `--expert-cache-gb` 参数与命中率日志。
5. **可选 4-bit 派生缓存（M4）**：离线工具把 FP8 专家 → Q4（per-128-block scale，avg 4.5bpw，16GB），写为派生文件；RAM 常驻；质量门禁：top-5 logits 对齐 + 50-token greedy 一致率 ≥98%。原始 FP8 文件不动。

### 4.5 核心权重驻留与内核清单

TensorN 提供：`CudaTensor<T>`、流/事件、cuBLAS BF16 GEMM（FP32 累加）、内存池、safetensors 解析（本项目只用其头解析思路，改为 mmap/pread 分页）。引擎新增内核（`src/kernels/`）：

| 类别 | 内核 | 备注 |
|---|---|---|
| FP8 | 原生 FP8 GEMV（e4m3 权重 + 寄存器内 fp8→half2 转换 + FP32 累加 + 每 128 块 scale 后乘） | 专家 decode 主路径；**不物化 BF16 权重** |
| FP8 | 原生 FP8 MMA GEMM（`mma.sync.m16n8k32.e4m3`，FP32 累加，128-K 分块 scale epilogue） | 专家 prefill；sm_120 实测 83 TFLOPS（BF16 的 2×） |
| 融合 | QKV+RoPE+写 KV；gate+up+SwiGLU；o_proj/down_proj β=1 累加残差 | 参考 CXX-Model-Inference fast_ops |
| 归一化 | RMSNorm（整头/分组 2048/8192）；gated RMSNorm | GDN 输出、hyperconn |
| GDN | causal depthwise conv1d（k=4，状态）；chunked delta rule（prefill）；recurrent（decode）；QK L2 norm | 复用/改造 CXX-Model-Inference |
| QSA | indexer qk 投影、4-token 均值压缩、RoPE、relu-score top-k（512 组）、mask 构建 | 与参考实现逐位对齐 |
| 注意力 | dense 因果 FA（S≤2048 直通）；稀疏 gather-FA（decode split-K、prefill 块稀疏），KV 读入时按需 FP8→BF16 | 选中 2048 token 用间接索引 |
| Hyperconn | down(8192→256)+SiLU+up(256→8192)+sigmoid 混合；注入权重 4×8192 | 与 MLP 融合可选 |
| MoE | top-8 softmax（重归一）、token 按专家排序/还原、加权求和；共享专家 SwiGLU + sigmoid 门 | |
| PLE | n-gram gather→dequant→key/value 投影→门控→分组 norm→空洞 depthwise conv（状态 9）+残差 | |
| 其他 | embedding lookup、采样（greedy/top-k/top-p）、KV 状态管理 | |

> 精度策略见 §4.9：**权重不物化反量化**；专家原生 FP8 计算（实测可行）；KV cache FP8 存储、使用时转换；GDN 状态/门控 FP32；所有矩阵乘 FP32 累加。

### 4.6 前向执行流（decode 单步）

```
ids → embed(row) → 复制 4 路（hyper 状态 8192）
for L in 0..39:
  if L==1: PLE(ids)  # 16 行磁盘查表 → 2048 → 门控注入 hyper 状态
  hyper1 = attn_mixer(h)             # 低秩门控 → 2048
  if GDN:  conv1d → qkv → g/beta → recurrent delta → gated norm → out_proj
  else:    qkv+gate → q/k norm → RoPE(64) → indexer top-512组 → sparse attention → ×sigmoid(gate) → o_proj
  h = hyper_state + inject(block_out)
  hyper2 = mlp_mixer(h)
  router → top-8 (+shared) → 专家分页器取权重 → expert GEMV ×8 + shared → 加权和
  h = hyper_state + inject(ffn_out)
h = model_mixer(h)  # 8192 → 2048
logits = lm_head(h) → 采样
```

### 4.7 上下文与稀疏注意力

- 短上下文（≤2048 token）：完整因果注意力直通（数学上等价于 indexer 全选），省掉 indexer 开销。
- 长上下文：indexer 每 4 token 压缩 key → relu(q·k) 打分 → top-512 组（2048 token）+ 尾部；KV 仍保留全部 token（后续步可能被重新选中）。
- decode 注意力：间接 gather 2048 个 K/V 行 → split-K FA（每 ~128 key 一个 block 合并 (m,l,o)），参考 CXX-Model-Inference 的 1933-token 优化（21ms→2ms）。
- 支持多轮对话：KV 只增量追加；GDN/PLE 状态随 token 流式更新；EOS 时 n-gram 窗口重置。

### 4.8 采样与生成

- 默认采样：T=1.0, top_k=20, top_p=0.95（官方 generation_config）；`--greedy` 用于对拍。
- EOS：248046 / 248044。
- MTP 投机解码：v1 关闭（0.91GB 权重按需才载入）。

### 4.9 无物化反量化的精度方案（含 KV cache）

**原则：FP8 只作为存储 + 计算输入格式，任何环节都不生成 BF16 权重副本；scale 在 FP32 累加之后统一施加。**

#### 4.9.1 已验证的硬件事实（RTX 5060 Ti / sm_120）

- 自定义 `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` 指令**可用且数值正确**（16×8×32 单测 max_err=0）。
- 实测吞吐：**FP8 83.2 TFLOPS vs BF16 41.9 TFLOPS（2.0×）**（寄存器驻留峰值，36 SM）。
- cuBLAS 的 FP8 GEMM 在 sm_120 返回 `CUBLAS_STATUS_NOT_SUPPORTED`，因此引擎走自写内核；这不影响可行性。
- 正确片段映射（已实测确定，DeepGEMM 同款）：
  - A（16×32, row-major）四寄存器：`a0=(row g, k 4t..4t+3)`，`a1=(row g+8, k 0..15)`，`a2=(row g, k 16..31)`，`a3=(row g+8, k 16..31)`；
  - B（k×8, col-major）两寄存器：`b0=(n g, k 0..15)`，`b1=(n g, k 16..31)`；
  - C（16×8 f32）：`c0,c1=(row g, col 2t/2t+1)`，`c2,c3=(row g+8)`。

#### 4.9.2 分层精度策略

| 组件 | 存储格式 | 计算方式 | 说明 |
|---|---|---|---|
| 路由专家（32.2GB） | FP8（checkpoint 原样，block [128,128] scale_inv F32） | prefill：原生 FP8 MMA，K 按 128 分块，FP32 累加后乘 `scale_inv`；decode：FP8 GEMV（寄存器内 fp8→half2，块内 FP32 累加，epilogue 乘 scale） | **不物化**；数值上比"先乘 scale 存 BF16 再算"更准 |
| lm_head（1.02GB） | 可选离线 FP8（逐通道/128 块 scale，M4） | FP8 GEMV + scale epilogue | decode 流量 1.02→0.51GB/token（约 -9% 延迟） |
| **KV cache** | **FP8 E4M3 + 逐头（或逐 token-头）scale**（M3 起默认） | 注意力读取时按需 FP8→BF16（gather 进 smem，无独立反量化 pass）；M4 可选 Q/K/V 全 FP8 MMA 注意力 | 128K 上下文：2.56GB → **1.28GB**，直接转成专家缓存 |
| indexer 压缩键 | FP8（每 4 token 1 个 key） | 读取时转换；scores 用 FP32 | 82MB→41MB @128K，可选 |
| GDN（2.02GB） | BF16（checkpoint 原样）；M4 可选离线 FP8 | BF16 GEMM/GEMV；递推在 FP32 | 门控/状态对量化敏感，v1 保持 |
| 核心注意力等（0.57GB） | BF16 | BF16 | |
| hyperconn / router / shared / PLE 投影 | BF16 | BF16 | |
| n-gram 表（20.5GB） | FP8（checkpoint 原样，标量 scale） | 纯查表：仅 16 行/token 转 BF16 后进入 PLE 投影 | 不存在计算精度损失问题 |
| GDN 递归状态 / 门控 g、β | — | FP32 | 常量 63MB |
| token embedding | BF16 | 查表 | 流量可忽略，不折腾 |

#### 4.9.3 数值误差分析

1. **FP8→BF16 转换本身无损**：e4m3 尾数 3 位 < BF16 7 位，任何 e4m3 值都能被 BF16 精确表示。
2. **真正的误差来源是 scale 乘法后的舍入**：
   - "物化反量化"路径：`round_bf16(fp8 × scale)`，每个权重引入 ~2⁻⁹ 相对误差，且 K 维求和前已失真；
   - 原生 FP8 路径：FP8 原始值直接参与乘法，128-K 块内 FP32 累加，最后乘 `scale`（FP32）→ 权重零额外舍入，精度更高。
3. **原生 FP8 路径新增的误差只有激活量化**：动态 per-token-per-128-block 的 e4m3 量化（官方 FP8 发布即按此方案产出/验证；vLLM 等主流框架同款）。decode 时激活是一行向量，量化误差对 logits 的影响可通过 top-k 对拍实测确认。
4. 结论：专家路径用原生 FP8 与 checkpoint 的"设计语义"一致；KV 用 FP8 是新增量化，需要单独做质量门禁（top-5 logits 与 BF16-KV 一致率 ≥99%，长上下文 NLL 偏移 <0.01）。

#### 4.9.4 KV cache 细节

- 布局：`[layer][2 KV heads][256 dim][S]`，K/V 各一份；scale 用 per-(layer, head, token) 的 FP32/FP16（每 token 每头 1 个，即 20KB/token → 20KB+2.5%）。
- 写入：QKV 融合内核在写 KV 前做动态量化（amax 规约 + e4m3 转换，warp 内完成，无额外 pass）。
- 读取：稀疏注意力按索引 gather 2048 个 key/value 行 → smem 时转 BF16；带宽减半直接体现在长上下文 decode。
- 收益：128K ctx 省 1.28GB 显存（全部转为专家缓存，约 +400 个专家命中率）；长上下文 decode 的 KV 读取量减半。
- 可选（M4，flag 关闭默认）：Q 也量化到 FP8，QK^T 与 PV 均走 FP8 MMA（每头独立 scale，softmax 前转 FP32）。2048 key 的 decode 注意力计算量很小，此项主要对超长 prefill 有意义，质量需门禁。

---

## 5. 性能预估（RTX 5060 Ti 16GB，batch=1）

| 场景 | 预估 | 主要瓶颈 |
|---|---|---|
| 模型加载（mmap 索引 + 核心 5.65GB 上卡） | 3–6s | PCIe（首次） |
| decode @8K ctx，专家缓存热（h≈80%） | **25–45 tok/s** | 核心 GEMV + 专家 PCIe |
| decode @128K ctx（h≈60%） | 18–30 tok/s | KV 增长 + 专家未命中 |
| prefill 1K（冷，专家全 miss） | 3–8s（150–350 tok/s） | NVMe 32GB 专家流 |
| prefill 1K（page cache 热） | 1.5–2.5s（400–700 tok/s） | PCIe + FP8 GEMM |
| n-gram 查表开销 | <0.5ms/token（热） | 4KB 随机读（仅冷） |
| M4 后（4-bit 专家 + lm_head FP8） | decode 40–60 tok/s；prefill 冷 <3s | — |

> 原生 FP8 MMA（83 TFLOPS）使 prefill 计算项在 1–4K 长度下不再是瓶颈（1K≈0.08s、4K≈0.3s 理论），剩余时间几乎全是专家权重流式 IO；这让"4-bit 专家缓存"的收益进一步集中到 IO 减半上。

---

## 6. 数值验证方案（与 PyTorch 参考逐步对齐）

1. `tools/reference_forward.py`：不依赖 transformers（本地 5.3.0 不支持该架构），按 modeling 代码用 PyTorch 流式实现（safetensors 逐层加载，FP8 反量化用官方公式），输出每层 hidden 统计 + top-10 logits；32GB RAM 下按层流式即可运行。
2. 引擎 `--selftest`：dump 同层 hidden / logits；验收：hidden cosine ≥ 0.9999，top-5 logits 一致，20 token greedy 完全一致（参考 CXX-Model-Inference 的 Astrai 验证标准）。
3. 模块级单测：RoPE（mRoPE 交错）、indexer top-k（对拍 mask）、GDN 单步/分块、FP8 blockwise dequant、PLE 哈希索引（对拍 token→16 索引）。
4. 稀疏注意力 mask：对 2048/4096/8192 长度检查选中集合与官方 `masking_utils` 一致（含尾组）。

---

## 7. 里程碑

> **实现进展（2026-12-06）**：M1/M2 已完成；M3 已落地动态增量 KV、分块长上下文 prefill、专家 VRAM LRU + 并行 pinned 暂存、n-gram 磁盘分页。实测（RTX 5060 Ti）：FP8 专家路径 top-5 logits 与参考一致，greedy 连贯（" Paris. The capital of Germany is Berlin..."）；decode ~6–8 tok/s（专家 IO 主导），prefill ~35–40 tok/s（长提示词 631 token / ~16s）。int4 专家派生缓存已生成（16.1GB），验证中。FP8 KV cache 尚未启用（当前 BF16）。

| 阶段 | 内容 | 验收 |
|---|---|---|
| **M0（已完成）** | 权重下载启动、架构分析、内存预算、方案评审 | 本文档 |
| **M1（已完成）** | safetensors 头解析 + mmap 分页层（q4info，33 分片 0.4s 打开）、FP8 反量化、n-gram 规格与查表（C++/Python 对拍一致）、PyTorch 流式参考（GDN 递推 + dense 注意力 + PLE + hyperconn，40 层双语言验证） | 参考输出 top-1 正确（France→" Paris" 17.28；中国首都→"北京" 17.06）；tokenizer 与官方 tiktoken 一致 |
| M2 | CUDA 主前向（GDN/注意力/PLE/hyperconn/MoE/采样），**MoE 原生 FP8 GEMV/GEMM（mma.m16n8k32，已实测映射与吞吐）**，专家同步加载，BF16 KV | 短上下文 chat 可跑通；20 token greedy 对齐 |
| M3 | 专家 VRAM LRU + 预取；n-gram 分页器优化；增量 decode；长上下文稀疏注意力；**FP8 KV cache（写入量化 + 读取转换）** | 8K ctx 30+ tok/s；128K ctx 可用；KV 质量门禁通过 |
| M4 | 融合内核、split-K、**可选 FP8 Q/K/V 注意力**、lm_head FP8、4-bit 专家派生缓存、核心 W8A16/FP8 | 40+ tok/s；全部质量门禁通过 |
| M5（可选） | Vision 编码器、MTP 投机解码、HTTP/CLI 服务化 | 图文输入可用 |

## 8. 主要风险与备选

| 风险 | 影响 | 备选 |
|---|---|---|
| ~~sm_120 FP8 指令不可用~~ | — | **已实测排除**：mma.m16n8k32 e4m3 正确运行，83 TFLOPS |
| FP8 激活量化精度（per-token-128 块） | logits 偏移 | 门禁用 top-5 一致率 + NLL；不达标时专家 GEMM 退回"fp8→smem BF16 + BF16 MMA"（仍不物化） |
| FP8 KV 质量 | 长上下文退化 | 默认仅存储 FP8、注意力算 BF16；门禁（top-5 ≥99%、NLL <0.01）；必要时回退 BF16 KV |
| 块尺度 epilogue 实现错误 | 数值错误 | 单测覆盖 [512,2048]/[2048,512] 全形状，对拍参考 dequant |
| NVMe 随机 4KB 性能差 | n-gram 冷启动慢 | 提高 QD、页缓存对齐、热点行二级缓存 |
| 专家路由局部性低于预期（h<50%） | decode 掉到 ~20 tok/s | 4-bit 专家（M4）；增大 VRAM 缓存（减 KV） |
| Windows WDDM 显存预留 | 可用 <15GB | 预留 1GB 余量；提供 `--expert-cache-gb` 手动调 |
| tokenizer 与 tiktoken 编码偏差 | 特殊 token/工具调用 ids 不一致 | tokenizer.json 先对齐简单对话；偏差则实现 tiktoken.model 解析 |
| 稀疏注意力 mask 语义差异 | 长上下文质量下降 | 先 dense 直通（≤2K），长上下文用参考 mask 对拍 |

## 9. 目录规划（建议）

```
D:\models\transformers\Qwen4-35B-A3B\        # 引擎仓库根（不移动 TensorN）
├── TensorN\                                 # 现有克隆（仅 include，不改上游）
├── weights\                                 # Q4E 引擎专用权重（38GB）：core.bin / ngram.bin / experts.bin / meta.json + tokenizer
├── src\
│   ├── main.cpp                             # CLI（chat / selftest / bench）
│   ├── engine.{hpp,cpp}                     # 调度与前向
│   ├── weights.{hpp,cpp}                    # safetensors 头解析 / 分页
│   ├── expert_cache.{hpp,cpp}               # 专家 LRU + 预取
│   ├── ngram_pager.{hpp,cpp}                # n-gram 行查表 + 页缓存
│   ├── tokenizer.hpp                        # tokenizer.json BPE
│   ├── sampling.{hpp,cpp}
│   ├── model\qwen4_model.cpp                # 层/模块组装
│   └── kernels\*.cu                         # 见 §4.5
├── tools\
│   ├── reference_forward.py                 # PyTorch 流式参考
│   ├── compare_logits.py
│   └── quantize_experts_int4.py             # M4 可选
├── docs\engine-plan.md                      # 本文档
└── build\
```

权重路径：`D:\models\Qwen4-35B-A3B-FP8`（独立于仓库，`--model` 指定）。

---

## 附录 A：已核实的关键常量

`vocab=248320, hidden=2048, hc_count=4, hc_lowrank=256, layers=40, full_attn@[3,7,...,39], GDN heads 16K/32V×128, attn 16Q/2KV×256, rotary 64, theta=1e7, mrope=[11,11,10], indexer 4Q+1K×128, compress=4, budget=2048, experts=256/top8+1, moe_inter=512, ple@layer1, ngram=3-gram, 16 heads×~10M×128, PLE conv k4/dilation3, rms_eps=1e-6, vision 27×1152/patch16/merge2/out2048`

## 附录 B：参考来源

- 权重与索引：`https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8`（config.json / model.safetensors.index.json / safetensors 头）
- 建模参考：`transformers` 主分支 `src/transformers/models/qwen4_moe/{configuration,modeling}_qwen4_moe.py`（本地副本 `/tmp/qwen4ref/`）
- 引擎参考：`D:\Developments\CXX\CXX-Model-Inference`（fast_ops、GDN、W8A16、split-K 注意力、验证工具链）
- 张量库：`TensorN`（readme.md、core/CUDA/*）

---

## 10. 实现状态与使用（2026-12-06）

### 10.1 权重已迁移为引擎专用 Q4E 格式（原始 60GB 已删除）

`D:\models\transformers\Qwen4-35B-A3B\weights`（38GB，随仓库管理）：

| 文件 | 内容 | 说明 |
|---|---|---|
| `core.bin` | 3.79GB | 线性权重 **INT8 逐输出通道**（含 lm_head、vision 线性层，scale 为 `<name>#scale`）；embed/归一化/conv3d/pos_embed/偏置保持 BF16/I64 |
| `ngram.bin` | 20.48GB | 128 个 n-gram 分片按行连续拼接（160,003,584 行 ×128B），引擎按全局行号直接寻址 |
| `experts.bin` | 16.15GB | INT4 行对打包专家（128×128 块尺度，stride 1,576,960） |
| `meta.json` | 张量表 + experts/ngram 元数据 | 引擎启动只读此文件建索引 |

打包工具：`tools/pack_q4e.py`（int8 逐行量化）+ `tools/quantize_experts_int4.py`。
引擎启动时把 INT8 核心权重在 GPU 上反量化为 BF16 常驻显存（行为与旧格式一致），专家走 INT4 缓存路径。

### 10.2 多模态（图像）已实现并验证

- 视觉塔：Conv3d(3→1152, k=(2,16,16)) patch embed、48×48 学习位置表双线性插值、轴向 2D RoPE（head_dim 72，theta=10000）、27 层 LayerNorm Transformer（qkv/MLP 带偏置、全注意力）、PatchMerger(4608→4608→2048)。
- 图像预处理：Qwen2VL smart resize（32 对齐，min 65536/engine cap 1,048,576 像素）、双线性缩放、±1 归一化、2×2 merge 块优先排列。
- 文本侧：图像 token 嵌入替换 + **mRoPE 三维位置**（T/H/W，sections [11,11,10]，图像后 `cur += max(h,w)/2`），chunked prefill 全程携带位置。
- 数值验证：与独立 Python 视觉参考逐阶段一致（patches cos=1.000000、vinput 0.999996、block0 0.99997、末层 0.997）。
- 实测：合成图（红圆+蓝方+文字"QWEN4 TEST"）输出 "图片展示了一个红色圆形，内部包含一个蓝色正方形，图片顶部有"QWEN4 TEST"文字。" —— 完全正确。
- 限制：仅图像（无视频时间戳路径）；图像像素默认上限 1M（VRAM 安全）；缩放用双线性（官方 PIL 双三次，差异很小）。

### 10.3 运行时与性能（RTX 5060 Ti 16GB）

- 动态增量 KV：不预分配；每全注意力层首次使用时 512 token 起按需翻倍（上限 `--ctx`，默认 131072），跨轮复用高水位。
- 专家：INT4 + VRAM LRU（默认 6GB ≈ 4085 槽位）+ 4 线程并行 `pread`/暂存；异步竞态已修复（线程内同步 H2D）。
- 实测（int4，6GB 缓存）：文本 decode **14.6–18.9 tok/s**（命中率 ~75%）；prefill ~35–40 tok/s（631-token 提示词分块 9.2s）；图像 256 token prefill 4.5s，decode 8–16 tok/s。
- 显存：权重 5.6GB(BF16 常驻) + 缓存 6GB + KV 动态 + 视觉 0.9GB（懒加载），空闲约 3GB。

### 10.4 使用

```bash
q4chat --model D:/models/transformers/Qwen4-35B-A3B/weights --text "中国的首都是" --greedy --max-new 16
q4chat --model D:/models/transformers/Qwen4-35B-A3B/weights --text "解释一下 MoE" --sample --max-new 128 --ctx 131072
q4chat --model D:/models/transformers/Qwen4-35B-A3B/weights --image photo.jpg --text "描述这张图片" --sample --max-new 64
# 自定义：--expert-cache-gb 8 / --expert-fp8（若仍有 FP8 目录）/ --prefill-chunk 512
```

### 10.5 明确未完成/后续

- Sparse QSA indexer 推理（当前全注意力层对全部 KV 做 dense 注意力；≤32K 上下文性能可接受）。
- FP8 KV cache（当前 BF16 KV）。
- 视频输入（时间戳/多帧路径）。
- MTP 投机解码。

---

## 11. CMake 构建与 OpenAI 兼容服务（2026-12-06）

### 11.1 纯 CMake 构建（已删除 build.bat）

- 生成器：`Visual Studio 18 2026`，预设见 `CMakePresets.json`
- CUDA 固定使用本机 **13.4**（`D:/x64/CUDA Kit/CUDA134`），通过 `QSERV_CUDA_DIR` /
  `CMAKE_CUDA_COMPILER` / `CUDAToolkit_ROOT` / `CudaToolkitDir` 四处注入
  （VS 自带的 `CUDA 13.3.targets` 只是集成文件名，实际调用 13.4 工具链）

```bash
cmake --preset vs2026
cmake --build --preset release        # 产物: build/Release/{q4chat,q4serve,q4info}.exe
# 自定义 CUDA 安装位置：
cmake --preset vs2026 -DQSERV_CUDA_DIR="D:/path/to/CUDA"
```

### 11.2 q4serve：OpenAI Chat Completions（按 cell.cpp agent 契约实现）

启动后读取 **`<exeDir>/config.json`**（`build/Release/config.json`，缺失时自动生成），
CLI 参数可覆盖配置。配置文件覆盖全部关键参数：

| 段 | 字段 | 说明 |
|---|---|---|
| `model` | `dir/id/context/expert_cache_gb/max_image_pixels/warmup` | 权重目录、模型名、上下文、专家缓存、图像像素上限 |
| `server` | `host/port/api_key/queue_size/event_log` | 监听地址、并发队列上限、Bearer 校验、JSONL 事件日志（相对 exeDir） |
| `prompt` | `effort_template/default_effort/system_prompt/assistant_prefix/think_open/think_close` | 系统提示词模板（`{effort}`）、默认思考强度、附加 system prompt、Qwen4 `<think>` 前缀 |
| `sampling` | `temperature/top_p/top_k/max_tokens/stop` | 请求未指定时的默认采样与停止串 |
| `tokenizer` | `json` | tokenizer.json 路径（空 = `<model>/tokenizer-compat/tokenizer.json`，回退 `<model>/tokenizer.json`） |
| `ids` | `vision_start/vision_end/image/eos/im_end` | 特殊 token 校验与结束判断 |

接口：
- `POST /v1/chat/completions`（同时支持 `stream:false` JSON 与 `stream:true` SSE；无 `/v1` 的旧路径 308 重定向）
- `GET /v1/models`（及 `/models`）、`GET /health`、`GET /v1/metrics`

与 agent 客户端的兼容点：
- **工具调用**：请求 `tools` 按 Qwen4 模板渲染 `<tools>`；模型输出 `<tool_call>` 解析为
  OpenAI `tool_calls`（`finish_reason="tool_calls"`）；历史 `assistant.tool_calls` 与
  `role:"tool"` 按官方模板回填，多轮工具结果验证通过。
- **流式**：`delta.content`、`delta.reasoning_content`（`<think>` 内容分流）、
  `delta.tool_calls`（结束时一次性下发完整调用）、`finish_reason`、`usage`
  （`stream_options.include_usage`）、`data: [DONE]`；15s 心跳 `: ping`。
- **多模态**：`content` 数组中的 `image_url.data:`(base64) 直接送入视觉塔
  （实测合成图描述完全正确）。
- **并发**：HTTP 处理并发（servic 线程池），推理经单工作线程 FIFO 串行化（单 GPU/KV），
  队列上限 `server.queue_size`，超出返回 429；`/health` 与 `/v1/metrics` 暴露队列与吞吐。

已验证（本机）：简单对话、流式对话、`tools` 调用（`get_weather`→Paris/Tokyo）、
多轮回传工具结果（18°C cloudy）、并发双请求、图像 data URL、配置驱动（端口/系统提示词生效）、
事件日志与指标。

### 11.3 预填充性能修复（2026-12-06，TTFT）

问题：agent 回合（~5K token、工具打开）prefill 曾需 **59.8s**，UI 显示"等待首字 74s"。
根因：MoE 预填充逐 token 逐专家执行小 GEMV，同一专家权重被每个 token 反复读取（权重流量 TB 级）。

修复：
1. **按专家分组预填充**：prefill 时把命中同一专家的所有 token 聚合，专家权重只读一次。
2. **INT4→BF16 反量化 + 张量核心 GEMM**：每个专家反量化到 BF16 暂存后，用 cuBLAS
   批量 GEMM（gate/up/down），替代 CUDA-core int4 GEMV。
3. 预填充分块默认提升为 **2048**（`model.prefill_chunk`，可配置）。

实测（Q4E / 6GB 专家缓存）：
- 5,048 token prompt：prefill **59.8s → 5.5s**（约 11×，~900 tok/s）
- 8,431 token prompt：TTFT **11.2s**（~750 tok/s）
- 工具调用/多轮回传回归通过（get_weather → Paris/Tokyo，21°C sunny）

注意：若客户端设置 `reasoning_effort=high`（UI"思考 高"），模型会先产出大量 reasoning
token，这些 token 以 `delta.reasoning_content` 实时流式返回；UI 的"首字"若只统计 content，
首字时间还需叠加思考时长。

### 11.4 INT8 核心与 W8A8 预填充（2026-12-06）

- 核心线性层从 BF16 改为 **INT8 逐行量化权重**（Q4E I8 直接拷贝；BF16 张量加载时 GPU
  逐行量化）：decode 走 INT8 GEMV（W8A16），prefill 走原生 INT8 tensor-core GEMM
  （`cublasGemmEx` + `CUBLAS_COMPUTE_32I`，逐行 scale 后处理；不支持时回退反量化+BF16）。
- 核心显存 5.62 → **3.33GB**，专家缓存提升到 8GB（5447 槽 × 1.58MB INT4）。
- 实测：decode **22.3–22.8 tok/s**（原 14.3，+57%）；prefill ~750 tok/s（2793 tok 3.7s，
  8.4K TTFT 11.2s）；短 prompt 固定开销 ~0.3–0.6s。
- 专家保持 **INT4**（用户确认可量化，无 FP8 还原需求）；`experts_fp8.bin` 路径代码保留但休眠。

### 11.5 可观测性与 effort 归属

- 每请求 stderr 一行：
  `[req <id>] prompt=<n> prefill=<ms>ms (<tok/s> tok/s) ttft=<ms>ms decode=<n> tok (<tok/s> tok/s) finish=<reason>`
- `/v1/metrics` 增加 `avg_prefill_tok_s`、`avg_decode_tok_s`（累计时间/累计 token）。
- **思考强度完全由客户端控制**：`reasoning_effort` 或 `chat_template_kwargs.reasoning_effort`；
  `enable_thinking:false` → off；请求未指定时按官方模板默认 `"high"`。服务端不做任何覆盖
  （config.json 已移除 `default_effort`）。
- 工具名归一：模型偶发输出 `GetWeather`，服务端按请求 `tools` 声明做大小写/符号无关匹配，
  返回声明的 `get_weather`。
- **思考分流修复（2026-12-06）**：官方模板在生成提示末尾已预填 `<think>`，模型输出直接就是
  思考正文（不含开头 `<think>`）。此前流式解析在 `</think>` 出现前把思考当正文发送，导致
  content 与 reasoning 重复、真正正文与工具调用无法流式输出。现统一用 `split_think_text()`
  按“思考已预填”状态拆分：`</think>` 前只发 `reasoning_content`，之后才发 `content`；
  最终组装同逻辑。`reasoning_effort=off` 时模板预填 `<think></think>`，直接输出正文。

### 11.6 KV 前缀复用与解码融合（2026-12-06）

**KV 前缀复用**
- 引擎新增 `save_snapshot()/load_snapshot()/prefill_continue()`：快照包含 10 层 KV、30 层
  GDN 循环状态（64MB）、conv 状态、PLE conv 状态、`pos/rope_next`、ngram 历史与最后一层
  logits；存放于 pinned host 内存。
- 服务端 `server.prefix_cache_mb`（默认 `-1`=自动：`model.context × 20KB/token × 1.125`，
  即一个满上下文快照 + 1/8 头部余量；`0` 关闭；显式正整数则按 MB 取）按“精确 token 前缀”
  做真正的 LRU（命中即刷新热度）：
  固定 system+tools 头单独打点（pinned，约 70–100MB，独占 `budget/8` 配额，仅在同配额
  pinned 超限时淘汰），完整 prompt 缓存受总预算约束；出现“只剩 pinned 条目、新快照无处可放”
  时宁可不缓存增量快照，也不为它挤掉稳定头部。
- 内置超时回收：`server.prefix_cache_ttl_sec`（默认 900s，0 关闭），后台回收线程每 15s
  清理空闲超时的快照；命中会刷新时间戳，正在使用的快照不会因超时被释放。
  `/v1/metrics` 暴露 `prefix_hits/prefix_tokens_reused/prefix_cache_used_mb/
  prefix_cache_entries/prefix_cache_ttl_sec`，每请求日志新增 `reuse=N`。
- 正确性：恢复后单步解码与原状态**逐位一致**（cos=1.0，maxdiff=0）。跨块续写与一次性预填
  存在 bf16 GEMM 形状差异，经 MoE 路由放大后 logits cos≈0.92，但贪心 token 一致；这是分块
  预填固有的数值差异（chunk=1/90/2048 之间同样存在），不影响语义。
- 多轮 agent 的系统提示+工具定义（1–2K token）每轮可直接复用，TTFT 预计下降 30–50%。

**解码 MoE 融合**
- 每 token 8 个专家的 4×8 次小 GEMV 合并为每层 4 次 launch：gate/up 融合、swiglu、
  down 分组（`Int4Ptrs` 按值传 8 组权重指针）、专家输出累加融合（保持逐专家 bf16 舍入顺序）。
- 实测（CLI，178 token prompt，8GB 专家缓存）：解码 **20.5 → 29.8 tok/s**（约 +45%），
  输出文本不变；层内 GPU 25–30ms，其中专家换入约 4–8ms（21–39 miss/token）。
- PLE 的 ngram 行 FP8→BF16 转换在多 token 预填时按 4 线程并行；KV 在预填前按 prompt 总长
  一次性扩容，避免分块中途扩容拷贝。

**原生分词器（2026-12-07）**
- 新增 `src/tokenizer/{tokenizer,unicode}.hpp`：直接加载 `tokenizer.json`，逐分支精确实现
  Qwen Split 正则（大小写缩写、`\s*[\r\n]+` 回溯、标点尾随 CRLF、`\s+(?!\S)` 留尾空格），
  只在真实 `added_tokens` 边界切分；byte-level BPE 以 token id 对建 rank 表 + 最小堆合并，
  长文 O(n log n)。
- `q4serve`/`q4chat` 移除 Python daemon 与 `tok.py` 子进程：tokenizer 路径默认
  `<model>/tokenizer-compat/tokenizer.json`（回退 `<model>/tokenizer.json`），
  `tokenizer.json` 配置项/`--tokenizer` 可覆盖；服务端启动打印 vocab 大小。
- 对拍 HF `tokenizers`：21,281 条用例（3,000 随机混排 + 18,247 空白/标点/特殊 token
  边界穷举）encode ids 与 decode 文本全部一致；100k 中文字符 174,953 ids 编码 39ms
  （HF 91ms）。

未纳入本轮（收益/成本或前提不足）：CUDA Graph（解码专家槽指针逐 token 变化，需大改 MoE
调度）、KV FP8（当前上下文长度下带宽非瓶颈，仅省内存）、INT4 tensor-core 预填、连续批处理、
视觉塔 INT8、MTP 投机（Q4E 未保留该头）。

### 11.7 无上限生成与稳定性（2026-12-06）

- `max_tokens` / `max_completion_tokens` **<= 0 表示不设上限**：一直生成到 EOS 或上下文用尽；
  `sampling.max_tokens` 默认改为 0。显式上限时才可能返回 `finish_reason="length"`。
- 上下文用尽映射为 OpenAI 错误：非流式 HTTP 400，body
  `{"error":{"message":...,"type":"invalid_request_error","code":"context_length_exceeded"}}`；
  流式先发 `{"error":{...,"code":"context_length_exceeded"}}` 事件，最后 finish_reason 为
  `error`。引擎用 `q4eng::ContextLengthError` 区分该情况。
- 每请求日志新增 `max_new=`（0 表示无上限），便于区分“被上限截断”。

稳定性加固：
- `CU_CHECK` 由 `abort()` 改为抛 `std::runtime_error`，CUDA 错误只让当前请求失败，不再杀进程。
- OpenMP 暂存/PLE 区不再向外抛异常：线程内捕获并通过原子标志汇总，循环结束后统一抛出。
- worker 对每个任务全路径捕获（含 `...`），任何异常都会设置 job error、`finished=true` 并唤醒
  等待者；收尾阶段单独 try/catch，保证 `active` 计数与事件日志不会中断循环。
- HTTP 处理器由 servic 统一捕获；流式路径额外捕获写入异常并置 `cancelled`；非流式等待 30 分钟
  超时返回 504；流式 15 分钟无任何增量视为停滞，发送错误事件并取消。
- 前缀快照恢复失败会清空缓存并回退到全量 prefill；快照保存失败只跳过缓存，不影响本次请求。
- tokenizer decode 返回 error 时抛出并结束该请求，避免空输出空转。
- 退出时通过 `stopping` 标志唤醒并 join worker，且保证引擎对象存活到 worker 退出之后。

### 11.8 BPB 评测基线（q4eval，2026-12-07）

- 新增 `q4eval`（`src/tools/q4eval.cpp`）与引擎 API `score_chunk` / `score_continue`：
  teacher-forced 逐位置 NLL（统一走 prefill W8A8 数值路径），lm_head 按 128 行分片 GEMM +
  `k_nll_rows`（max + 双精度 log-sum-exp）；BPB 分母取 byte-level 分词器逐 token 字节 LUT
  （`decode_one(id).size()`），语料先做 `decode(encode)==bytes` 回环断言。
- 协议：非重叠窗口 `--window`（窗口内按 `--prefill-chunk` 续跑、窗口间复位），所有“有下一
  token”的位置计分；`--expert-source int4|fp8` 切专家源；`--json-out` 输出两臂可 diff 的
  JSON。两臂共享 INT8 core，结果为 engine BPB（非上游 checkpoint BPB）。
- 确定性：同语料两次运行 NLL 汇总逐位一致；`q4chat --prefix-test` 回归通过。
- 块边界交叠校验（W8A8 分片 vs decode GEMV 最后一行的 logits）：典型差 1e-3–3e-2 nats，
  个别行 ~0.17——INT8 激活量化的固有差异，与专家源无关，两臂完全相同并抵消。
- 首批数字（RTX 5060 Ti 16 GB、8 GB 专家缓存、window 8192 / chunk 2048、仓库 README +
  本设计文档，临时语料仅作行为基线）：INT4 专家合计 BPB **0.764**（14,103 token，
  ppl 4.42）；README 0.658 / engine-plan 0.784。FP8 参考臂待 `experts_fp8.bin` 生成
  （`tools/pack_experts_fp8.py`，上游 Qwen4-35B-A3B-FP8，约 32 GB）后补齐。
- 加固：`expert_source="fp8"` 但 blob 缺失时构造即抛错（不再静默回退 INT4）；
  `q4chat --expert-fp8` 现在真正设置 `expert_source`。

### 11.9 原生 NVFP4 专家路径（2026-12-07）

目标：跳过 FP8 参考臂，直接让引擎在 Blackwell 上用硬件 FP4 张量核心算专家
（`expert_source="nvfp4"` / `q4chat --expert-nvfp4`）。

可行性结论（本机 CUDA 13.4 + RTX 5060 Ti, sm_120）：
- cuBLASLt 的 NVFP4 块缩放 GEMM 在 sm_120 返回 `CUBLAS_STATUS_NOT_SUPPORTED`
  （与早前 cuBLAS FP8 的行为一致，`CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`
  枚举存在但设备不支持）。
- 裸 `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
  .row.col.f32.e2m1.e2m1.f32.ue4m3` 在 **sm_120a** 上可用（需
  `--generate-code=arch=compute_120a`，CMake 默认已改为 120a；普通 120 构建
  自动落到反量化兜底路径）。指令要求：A/B 每字节 2 个连续 K 元素（偶数 k 在低
  半字节），K=64 内每行 4 个 UE4M3 缩放（每 16 元素一个），缩放经 32 位寄存器
  按字打包；单 warp 微测试与双精度参考 rel=0 完全一致。

格式（与 CUTLASS `SM120_16x8x64_TN_VS` trait 布局一致）：
- 每专家 stride 1,773,568 B（4096 对齐）：[gate/up/down NVFP4 pack 各 512KB]
  [每投影 [N][K/16] 的 UE4M3 缩放各 64KB][3 个 FP32 全局缩放]。
- 两级缩放：`s0 = amax/(6*448)`，块缩放 `amax_block/(6*s0)` 截断到 [0,448]，
  `q = w/(s0*块缩放)` 舍入到 E2M1。生成：`tools/quantize_experts_nvfp4.py`
  （上游 FP8 分片按 128×128 反量化后再量化，18.2 GB）。

内核与集成：
- 预填（M>1，W4A4）：`k_nvfp4_gemm`，block=8 warp=64 列、warp 8 列，M 按 128
  行分块；激活每层量化一次（`k_amax_f32` + `k_fp4_inv_scale` + `k_quant_fp4_rows`），
  按专家 gather（`k_gather_rows_u8`）后 gate/up MMA → swiglu → 再量化 → down MMA。
- 解码（M=1，W4A16）：`k_nvfp4_gemv2_grouped` / `k_nvfp4_gemv_grouped`
  （每 warp 一行，lane 8 元素对应一个 16 元素缩放块）。
- `ExpertCache` 新增 mode 3；加载器 `expert_source="nvfp4"` 缺文件即抛错；
  预填块大小需 128 的倍数。
- 兜底：`Q4_NVFP4_NOMMA=1` 或非 120a 构建走 `k_dequant_nvfp4` → BF16 GEMM
  （同权重、参考数值）；`Q4_NV4_DEBUG=1` 打印每阶段诊断。

验证（合成随机专家权重，18.2 GB，见 `work/gen_synth_nvfp4.py`）：
- 单 warp 指令测试 rel=0；GEMM 原型四组形状（含 M 尾部）rel≈2.6e-3（bf16 输出舍入）。
- 引擎级：同语料两次运行 NLL 逐位一致；MMA 与 dequant 臂 BPB 差 −0.08
  （同为随机权重，差异来自激活 FP4 量化），PPL 量级一致。
- 随机权重下 `--prefix-test` 两臂均不收敛（路由近均匀、对微扰敏感），
  真实训练权重预期恢复到 int4 的通过状态，待真实转换后确认。
- 观察：合成权重路由均匀 → 每 chunk 触及全部专家、命中率≈0，预填耗时被
  专家流式 IO 主导（MMA 与反量化臂 ~10s/512tok 持平）；FP4 计算收益需在真实
  偏斜路由/命中率下才显现。解码 GEMV 约 9.6 tok/s（int4 14.5，+12% 字节且
  kernel 未优化），后续可做双行/双投影融合与 scale 提升。
- 教训：激活的全局 s0 与 swiglu 的 s0 必须分缓冲（共用会导致逐专家几何衰减，
  已修）。

预填吞吐优化（全层批处理，同日）：
- 原先按专家串行 launch（gate 每个专家只铺 8 个 block，层内约千次 launch）。
  改为全层批处理：`k_nvfp4_moe_gu` 一次 launch 覆盖所有活跃专家的 gate+up
  （grid 16×256，blockIdx.y=专家、指针数组取权重），`k_nvfp4_moe_down`
  一次、`k_nvfp4_moe_combine` 一次（按 top-k rank 固定顺序合并，无原子、
  确定性）；激活量化每层一次。层内 launch ~1000 → 7。
- 微基准（E=128 活跃专家、权重常驻 VRAM、含 launch 开销）：T=16 每层
  1.7 ms（19.9 TFLOPS 有效），T=64 每层 2.6 ms（52.5 TFLOPS 有效）；
  对照 dequant+BF16 每专家路径 9.0–9.8 ms/层 → 分别 5.7× / 3.7×。
  T=64 的有效吞吐已高于 cuBLAS BF16 的 44.7 TFLOPS。
- 端到端在合成权重（命中率≈0、专家流式 IO 主导）下看不出差异
  （512-token 评测 ~10–12 s 均为 IO 时间）；真实偏斜路由、缓存命中率高时
  该计算收益才会体现。
- 修正：down 内核按 128 行分块读取，专家本地尾部会多读最多 127 行
  （写入有行号保护）→ 批处理缓冲统一加 128 行 padding。确定性与回归通过。

待办：下载上游 `Qwen/Qwen4-35B-A3B-FP8`（约 34 GB）→ 生成真实
`weights/experts_nvfp4.bin` → `q4eval --expert-source nvfp4` 对照 int4 的
BPB 与预填吞吐。
