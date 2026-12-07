// Qwen4-35B-A3B inference engine: CUDA kernels + forward orchestration.
#include "engine.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <omp.h>

// Native NVFP4 tensor-core path (mma.sync block-scale) requires sm_120a codegen;
// set from CMake when CMAKE_CUDA_ARCHITECTURES contains 120a. Without it the
// engine still loads NVFP4 experts but computes via dequant -> BF16 GEMM.
#ifndef Q4_ENGINE_NVFP4_MMA
#define Q4_ENGINE_NVFP4_MMA 0
#endif

#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/ngram_index.hpp"
#include "core/safetensors.hpp"

namespace q4eng {

using bf16 = __nv_bfloat16;

#define CU_CHECK(x)                                                                      \
    do {                                                                                 \
        cudaError_t e_ = (x);                                                            \
        if (e_ != cudaSuccess) {                                                         \
            char msg_[256];                                                              \
            std::snprintf(msg_, sizeof(msg_), "CUDA error %s at %s:%d",                  \
                          cudaGetErrorString(e_), __FILE__, __LINE__);                   \
            throw std::runtime_error(msg_);                                              \
        }                                                                                \
    } while (0)

#define CUBLAS_CHECK(x)                                                      \
    do {                                                                     \
        cublasStatus_t s_ = (x);                                             \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                   \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)s_,      \
                         __FILE__, __LINE__);                                \
            std::abort();                                                    \
        }                                                                    \
    } while (0)

__device__ __forceinline__ bf16 f2bf(float v) { return __float2bfloat16(v); }
__device__ __forceinline__ float bf2f(bf16 v) { return __bfloat162float(v); }

static uint16_t f32_to_bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static float bf16_bits_to_f32(uint16_t v) {
    uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float fp8_e4m3_to_f32(uint8_t v) {
    const uint32_t s = v >> 7;
    const uint32_t e = (v >> 3) & 0xF;
    const uint32_t m = v & 0x7;
    float val;
    if (e == 0) val = (static_cast<float>(m) / 8.0f) * std::exp2(-6.0f);
    else if (e == 15 && m == 7) val = 0.0f;  // NaN guard
    else val = (1.0f + static_cast<float>(m) / 8.0f) * std::exp2(static_cast<float>(e) - 7.0f);
    return s ? -val : val;
}

// ---------------------------------------------------------------------------
// device helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* scratch) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) scratch[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? scratch[threadIdx.x] : 0.f;
    if (wid == 0) {
        v = warp_reduce_sum(v);
        if (threadIdx.x == 0) scratch[0] = v;
    }
    __syncthreads();
    float r = scratch[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.f + __expf(-x)); }

// ---------------------------------------------------------------------------
// kernels
// ---------------------------------------------------------------------------
__global__ void k_embed_hyper(bf16* out, const bf16* table, const int32_t* ids, int S, int H) {
    int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H; i += blockDim.x * gridDim.x) {
        bf16 v = table[(size_t)ids[t] * H + i];
        out[(size_t)t * (4 * H) + i] = v;
        out[(size_t)t * (4 * H) + H + i] = v;
        out[(size_t)t * (4 * H) + 2 * H + i] = v;
        out[(size_t)t * (4 * H) + 3 * H + i] = v;
    }
}

__global__ void k_rmsnorm(bf16* out, const bf16* x, const bf16* w, int D, int G, float eps) {
    __shared__ float sh[32];
    int r = blockIdx.x;
    const bf16* xr = x + (size_t)r * D;
    bf16* orow = out + (size_t)r * D;
    for (int g = 0; g < D; g += G) {
        const bf16* xg = xr + g;
        bf16* og = orow + g;
        float s = 0.f;
        for (int i = threadIdx.x; i < G; i += blockDim.x) {
            float v = bf2f(xg[i]);
            s += v * v;
        }
        float inv = rsqrtf(block_reduce_sum(s, sh) / (float)G + eps);
        for (int i = threadIdx.x; i < G; i += blockDim.x) {
            og[i] = f2bf(bf2f(xg[i]) * inv * (1.f + bf2f(w[g + i])));
        }
    }
}

__global__ void k_rmsnorm_gated(bf16* out, const bf16* x, const bf16* gate, const bf16* w, int D,
                                float eps) {
    __shared__ float sh[32];
    int r = blockIdx.x;
    const bf16* xr = x + (size_t)r * D;
    const bf16* gr = gate + (size_t)r * D;
    bf16* o = out + (size_t)r * D;
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = bf2f(xr[i]);
        s += v * v;
    }
    float inv = rsqrtf(block_reduce_sum(s, sh) / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float xv = bf2f(xr[i]) * inv * bf2f(w[i]);
        float gv = 1.f / (1.f + __expf(-bf2f(gr[i])));
        o[i] = f2bf(xv * gv);
    }
}

// mRoPE: positions are per-token (T,H,W) triplets. Text-only passes pos==nullptr and a scalar.
// Frequency layout matches Qwen4: H overrides indices 1,4..31; W overrides 2,5..29.
__global__ void k_rope_mrope(bf16* q, bf16* k, int S, int nq, int nk, int dim, int rope,
                             float theta, const int32_t* pos, int32_t scalar_pos) {
    int idx = blockIdx.x;
    int tot = nq + nk;
    int t = idx / tot, h = idx % tot;
    bf16* base = (h < nq) ? q + ((size_t)t * nq + h) * dim : k + ((size_t)t * nk + (h - nq)) * dim;
    int i = threadIdx.x;
    if (i >= rope / 2) return;
    float invf = expf(-2.0f * (float)i / (float)rope * logf(theta));
    int g = 0;
    if (i < 33 && (i % 3) == 1) g = 1;
    else if (i < 30 && (i % 3) == 2) g = 2;
    int32_t pv = pos ? pos[(size_t)g * S + t] : (scalar_pos + t);
    float ang = (float)pv * invf;
    float c = cosf(ang), s = sinf(ang);
    float a = bf2f(base[i]), b = bf2f(base[i + rope / 2]);
    base[i] = f2bf(a * c - b * s);
    base[i + rope / 2] = f2bf(b * c + a * s);
}

// ---------------- vision kernels ----------------
__global__ void k_layernorm(bf16* out, const bf16* x, const bf16* w, const bf16* b, int D,
                            float eps) {
    __shared__ float sh[32];
    int r = blockIdx.x;
    const bf16* xr = x + (size_t)r * D;
    bf16* o = out + (size_t)r * D;
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += bf2f(xr[i]);
    float mean = block_reduce_sum(s, sh) / (float)D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = bf2f(xr[i]) - mean;
        ss += d * d;
    }
    float inv = rsqrtf(block_reduce_sum(ss, sh) / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        o[i] = f2bf((bf2f(xr[i]) - mean) * inv * bf2f(w[i]) + bf2f(b[i]));
}

__global__ void k_add_bias(bf16* x, const bf16* bias, int rows, int D) {
    int r = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < D; i += blockDim.x * gridDim.x)
        x[(size_t)r * D + i] = f2bf(bf2f(x[(size_t)r * D + i]) + bf2f(bias[i]));
}

__global__ void k_gelu_tanh(bf16* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = bf2f(x[i]);
    float t = tanhf(0.7978845608f * (v + 0.044715f * v * v * v));
    x[i] = f2bf(0.5f * v * (1.f + t));
}

__global__ void k_gelu_erf(bf16* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = bf2f(x[i]);
    x[i] = f2bf(0.5f * v * (1.f + erff(v * 0.70710678f)));
}

__global__ void k_pos_gather(bf16* out, const bf16* table, const int32_t* idx, const float* wgt,
                             int P, int D, int taps) {
    int p = blockIdx.y;
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < D; d += blockDim.x * gridDim.x) {
        float acc = 0.f;
        for (int t = 0; t < taps; ++t) {
            int id = idx[(size_t)p * taps + t];
            acc += wgt[(size_t)p * taps + t] * bf2f(table[(size_t)id * D + d]);
        }
        out[(size_t)p * D + d] = f2bf(acc);
    }
}

// Axial 2D vision RoPE over the full head dim (head_dim = 72 here).
__global__ void k_rope_vision(bf16* q, bf16* k, int P, int heads, int dim, float theta,
                              const int32_t* hpos, const int32_t* wpos) {
    int idx = blockIdx.x;   // (patch * 2 + is_k) * heads + head
    int isk = idx % 2;
    int rest = idx / 2;
    int h = rest % heads, p = rest / heads;
    bf16* base = isk ? (k + ((size_t)p * heads + h) * dim) : (q + ((size_t)p * heads + h) * dim);
    int half = dim / 2;        // 36
    int nfreq = half / 2;      // 18
    int i = threadIdx.x;
    if (i >= half) return;
    int fj = i % nfreq;
    float invf = expf(-2.0f * (float)fj / (float)half * logf(theta));
    int posv = (i < nfreq) ? hpos[p] : wpos[p];
    float ang = (float)posv * invf;
    float c = cosf(ang), s = sinf(ang);
    float a = bf2f(base[i]), b = bf2f(base[i + half]);
    base[i] = f2bf(a * c - b * s);
    base[i + half] = f2bf(b * c + a * s);
}

__global__ void k_split_qkv(bf16* q, bf16* k, bf16* v, const bf16* qkv, int P, int heads, int dim) {
    int t = blockIdx.y, h = blockIdx.x;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        size_t s = ((size_t)t * 3 * heads + h) * dim + i;
        size_t base = ((size_t)t * 3 + 0) * heads * dim + (size_t)h * dim;
        q[((size_t)t * heads + h) * dim + i] = qkv[base + i];
        k[((size_t)t * heads + h) * dim + i] = qkv[base + (size_t)heads * dim + i];
        v[((size_t)t * heads + h) * dim + i] = qkv[base + (size_t)2 * heads * dim + i];
        (void)s;
    }
}

__global__ void k_f32_to_bf16_strided(bf16* dst, const float* src, int rows, int cols, int ld) {
    int p = blockIdx.y;
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < cols; d += blockDim.x * gridDim.x)
        dst[(size_t)p * ld + d] = f2bf(src[(size_t)p * cols + d]);
}

// scores[p][t] = sum_d q[p][off+d] * k[t][off+d]  (row stride D)
__global__ void k_attn_qk(float* s, const bf16* q, const bf16* k, int P, int HD, int D, int off,
                          float scale) {
    int p = blockIdx.x;
    const bf16* qp = q + (size_t)p * D + off;
    for (int t = threadIdx.x; t < P; t += blockDim.x) {
        const bf16* kp = k + (size_t)t * D + off;
        float acc = 0.f;
        for (int d = 0; d < HD; ++d) acc += bf2f(qp[d]) * bf2f(kp[d]);
        s[(size_t)p * P + t] = acc * scale;
    }
}

// out[p][off+d] = sum_k pmat[p][k] * v[k][off+d]  (v row stride D)
__global__ void k_attn_pv(bf16* out, const bf16* pmat, const bf16* v, int P, int HD, int D,
                          int off) {
    int p = blockIdx.y;
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < HD; d += blockDim.x * gridDim.x) {
        float acc = 0.f;
        const bf16* pp = pmat + (size_t)p * P;
        const bf16* vp = v + off + d;
        for (int k = 0; k < P; ++k) acc += bf2f(pp[k]) * bf2f(vp[(size_t)k * D]);
        out[(size_t)p * D + off + d] = f2bf(acc);
    }
}

__global__ void k_add_bf16(bf16* a, const bf16* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    a[i] = f2bf(bf2f(a[i]) + bf2f(b[i]));
}

__global__ void k_fill_image_rows(bf16* h, const bf16* feat, int t0, int n, int H) {
    int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H; i += blockDim.x * gridDim.x) {
        bf16 v = feat[(size_t)t * H + i];
        bf16* row = h + (size_t)(t0 + t) * (4 * H);
        row[i] = v;
        row[H + i] = v;
        row[2 * H + i] = v;
        row[3 * H + i] = v;
    }
}

__global__ void k_split_qgate(bf16* dq, bf16* dg, const bf16* qg, int S) {
    int t = blockIdx.y, h = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 256) return;
    dq[((size_t)t * 16 + h) * 256 + i] = qg[((size_t)t * 16 + h) * 512 + i];
    dg[((size_t)t * 16 + h) * 256 + i] = qg[((size_t)t * 16 + h) * 512 + 256 + i];
}

__global__ void k_kv_write(bf16* ck, bf16* cv, const bf16* k, const bf16* v, int nk, int pos0,
                           int dim) {
    int h = blockIdx.x, t = blockIdx.y;
    int i = threadIdx.x;
    if (i >= dim) return;
    size_t dst = (size_t)(pos0 + t) * (nk * dim) + h * dim + i;
    ck[dst] = k[((size_t)t * nk + h) * dim + i];
    cv[dst] = v[((size_t)t * nk + h) * dim + i];
}

__global__ void k_softmax_causal(float* s, bf16* p, int nkeys, int qoff, float scale) {
    __shared__ float sh[32];
    __shared__ float smax[32];
    int r = blockIdx.x;
    int limit = (qoff < 0) ? (nkeys - 1) : (qoff + r);
    float* row = s + (size_t)r * nkeys;
    bf16* prow = p + (size_t)r * nkeys;
    float m = -INFINITY;
    for (int j = threadIdx.x; j <= limit; j += blockDim.x) {
        row[j] *= scale;
        m = fmaxf(m, row[j]);
    }
    {
        int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
        float v = m;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (lane == 0) smax[wid] = v;
        __syncthreads();
        int nw = (blockDim.x + 31) >> 5;
        v = (threadIdx.x < nw) ? smax[threadIdx.x] : -INFINITY;
        if (wid == 0) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
            if (threadIdx.x == 0) smax[0] = v;
        }
        __syncthreads();
        m = smax[0];
        __syncthreads();
    }
    float sum = 0.f;
    for (int j = threadIdx.x; j <= limit; j += blockDim.x) {
        float e = __expf(row[j] - m);
        row[j] = e;
        sum += e;
    }
    sum = block_reduce_sum(sum, sh);
    float inv = 1.f / sum;
    for (int j = threadIdx.x; j < nkeys; j += blockDim.x) {
        prow[j] = (j <= limit) ? f2bf(row[j] * inv) : f2bf(0.f);
    }
}

// Chunked (flash-style) decode attention over a growing KV cache.
// Layout: cache[(token) * (nk*dim) + kv_head*dim + d]. Bounded shared memory.
__global__ void k_attn_decode(bf16* out, const bf16* q, const bf16* ck, const bf16* cv, int npos,
                              int nq, int nk, int dim, float scale, int chunk) {
    extern __shared__ float sh[];
    float* scores = sh;          // [chunk]
    float* scratch = sh + chunk; // [64]
    int h = blockIdx.x;
    int kv = h / (nq / nk);
    int tid = threadIdx.x;
    const bf16* qh = q + (size_t)h * dim;
    int nwarp = blockDim.x / 32;
    int warp = tid / 32, lane = tid & 31;
    float m = -INFINITY, l = 0.f, o_val = 0.f;
    for (int base = 0; base < npos; base += chunk) {
        int len = min(chunk, npos - base);
        for (int kk = warp; kk < len; kk += nwarp) {
            float acc = 0.f;
            const bf16* kp = ck + (size_t)(base + kk) * (nk * dim) + kv * dim;
            for (int d = lane; d < dim; d += 32) acc += bf2f(qh[d]) * bf2f(kp[d]);
            acc = warp_reduce_sum(acc);
            if (lane == 0) scores[kk] = acc * scale;
        }
        __syncthreads();
        float mx = -INFINITY;
        for (int kk = tid; kk < len; kk += blockDim.x) mx = fmaxf(mx, scores[kk]);
        {
            __shared__ float sm[32];
            int lane2 = tid & 31, wid = tid >> 5;
            float v = mx;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
            if (lane2 == 0) sm[wid] = v;
            __syncthreads();
            int nwl = (blockDim.x + 31) >> 5;
            v = (tid < nwl) ? sm[tid] : -INFINITY;
            if (wid == 0) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
                if (tid == 0) sm[0] = v;
            }
            __syncthreads();
            mx = sm[0];
            __syncthreads();
        }
        float m_new = fmaxf(m, mx);
        float alpha = (m == -INFINITY) ? 0.f : __expf(m - m_new);
        m = m_new;
        l *= alpha;
        o_val *= alpha;
        float lsum = 0.f;
        for (int kk = tid; kk < len; kk += blockDim.x) {
            float e = __expf(scores[kk] - m);
            scores[kk] = e;
            lsum += e;
        }
        lsum = block_reduce_sum(lsum, scratch);
        l += lsum;
        __syncthreads();
        if (tid < dim) {
            float acc = 0.f;
            for (int kk = 0; kk < len; ++kk)
                acc += scores[kk] * bf2f(cv[(size_t)(base + kk) * (nk * dim) + kv * dim + tid]);
            o_val += acc;
        }
        __syncthreads();
    }
    if (tid < dim) out[(size_t)h * dim + tid] = f2bf(o_val / l);
}

__global__ void k_conv1d_silu(bf16* out, const bf16* x, const bf16* w, float* state, int S, int C,
                              int K, int dil) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int hist = (K - 1) * dil;
    float buf[16];
    for (int i = 0; i < hist; ++i) buf[i] = state[(size_t)c * hist + i];
    for (int t = 0; t < S; ++t) {
        float acc = 0.f;
        for (int j = 0; j < K; ++j) {
            int p = t - (K - 1 - j) * dil;
            float v = (p == t) ? bf2f(x[(size_t)t * C + c]) : buf[p - (t - hist)];
            acc += v * bf2f(w[c * K + j]);
        }
        out[(size_t)t * C + c] = f2bf(silu_f(acc));
        for (int i = 0; i < hist - 1; ++i) buf[i] = buf[i + 1];
        buf[hist - 1] = bf2f(x[(size_t)t * C + c]);
    }
    for (int i = 0; i < hist; ++i) state[(size_t)c * hist + i] = buf[i];
}

__global__ void k_gdn_gb(float* gg, float* bb, const bf16* a, const bf16* b, const bf16* alog,
                         const bf16* dt, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int h = i % 32;
    float x = bf2f(a[i]) + bf2f(dt[h]);
    float sp = x > 20.f ? x : log1pf(__expf(x));
    gg[i] = -__expf(bf2f(alog[h])) * sp;
    bb[i] = 1.f / (1.f + __expf(-bf2f(b[i])));
}

__global__ void k_gdn_recurrent(bf16* o, const bf16* qkv, const float* g, const float* beta,
                                float* state, int S) {
    extern __shared__ float sm[];
    float* st = sm;             // 128*128
    float* sk = sm + 128 * 128; // 128
    float* sq = sk + 128;       // 128
    float* sh = sq + 128;       // 64 scratch
    int h = blockIdx.x, tid = threadIdx.x;
    for (int i = tid; i < 128 * 128; i += blockDim.x) st[i] = state[(size_t)h * 16384 + i];
    __syncthreads();
    int kh = h / 2;
    for (int t = 0; t < S; ++t) {
        const bf16* qp = qkv + (size_t)t * 8192 + kh * 128;
        const bf16* kp = qkv + (size_t)t * 8192 + 2048 + kh * 128;
        const bf16* vp = qkv + (size_t)t * 8192 + 4096 + h * 128;
        float kv_ = bf2f(kp[tid]);
        float qv = bf2f(qp[tid]);
        float nk = block_reduce_sum(kv_ * kv_, sh);
        float nq = block_reduce_sum(qv * qv, sh);
        sk[tid] = kv_ * rsqrtf(nk + 1e-6f);
        sq[tid] = qv * rsqrtf(nq + 1e-6f) * 0.08838835f;
        __syncthreads();
        float b = beta[t * 32 + h];
        float decay = __expf(g[t * 32 + h]);
        float vv = bf2f(vp[tid]);
        for (int k = 0; k < 128; ++k) st[k * 128 + tid] *= decay;
        __syncthreads();
        float kvmem = 0.f;
        for (int k = 0; k < 128; ++k) kvmem += st[k * 128 + tid] * sk[k];
        float delta = (vv - kvmem) * b;
        for (int k = 0; k < 128; ++k) st[k * 128 + tid] += sk[k] * delta;
        __syncthreads();
        float outv = 0.f;
        for (int k = 0; k < 128; ++k) outv += st[k * 128 + tid] * sq[k];
        o[(size_t)t * 4096 + h * 128 + tid] = f2bf(outv);
    }
    for (int i = tid; i < 128 * 128; i += blockDim.x) state[(size_t)h * 16384 + i] = st[i];
}

__global__ void k_fp8_gemv(bf16* y, const bf16* x, const uint8_t* w, const float* scale, int N,
                           int K) {
    int gwarp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (gwarp >= N) return;
    int n = gwarp;
    int Kb = K >> 7;
    float total = 0.f;
    for (int kb = 0; kb < Kb; ++kb) {
        uint32_t u = *reinterpret_cast<const uint32_t*>(w + (size_t)n * K + (kb << 7) + (lane << 2));
        half2 h01 = __nv_cvt_fp8x2_to_halfraw2((unsigned short)(u & 0xFFFFu), __NV_E4M3);
        half2 h23 = __nv_cvt_fp8x2_to_halfraw2((unsigned short)(u >> 16), __NV_E4M3);
        const bf16* xp = x + (kb << 7) + (lane << 2);
        float acc = __half2float(h01.x) * bf2f(xp[0]) + __half2float(h01.y) * bf2f(xp[1]) +
                    __half2float(h23.x) * bf2f(xp[2]) + __half2float(h23.y) * bf2f(xp[3]);
        acc = warp_reduce_sum(acc);
        if (lane == 0) total += acc * scale[(size_t)(n >> 7) * Kb + kb];
    }
    if (lane == 0) y[n] = f2bf(total);
}

__global__ void k_bf16_gemv_bf16(bf16* y, const bf16* x, const bf16* w, int N, int K) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    const bf16* row = w + (size_t)warp * K;
    float acc = 0.f;
    for (int k = lane * 8; k < K; k += 256) {
        uint4 uw, ux;
        std::memcpy(&uw, row + k, 16);
        std::memcpy(&ux, x + k, 16);
        const uint32_t* aw = reinterpret_cast<const uint32_t*>(&uw);
        const uint32_t* bx = reinterpret_cast<const uint32_t*>(&ux);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aw[j]));
            float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bx[j]));
            acc += a.x * b.x + a.y * b.y;
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = f2bf(acc);
}

__global__ void k_bf16_gemv_f32(float* y, const bf16* x, const bf16* w, int N, int K) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    const bf16* row = w + (size_t)warp * K;
    float acc = 0.f;
    for (int k = lane * 8; k < K; k += 256) {
        uint4 uw, ux;
        std::memcpy(&uw, row + k, 16);
        std::memcpy(&ux, x + k, 16);
        const uint32_t* aw = reinterpret_cast<const uint32_t*>(&uw);
        const uint32_t* bx = reinterpret_cast<const uint32_t*>(&ux);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aw[j]));
            float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bx[j]));
            acc += a.x * b.x + a.y * b.y;
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = acc;
}

// Multi-token (prefill) variants: one expert's weights serve T tokens.
// idx[t] selects the x row; idx==nullptr means packed rows (y row t from x row t).
__global__ void k_int4_gemv_mt(bf16* y, const bf16* x, const int32_t* idx, const uint8_t* w,
                               const float* scale, int N, int K, int T) {
    int rp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int t = blockIdx.y;
    if (rp >= N / 2 || t >= T) return;
    const bf16* xrow = x + (size_t)(idx ? idx[t] : t) * K;
    const uint8_t* row = w + (size_t)rp * K;
    int Kb = K >> 7;
    float a0 = 0.f, a1 = 0.f;
    for (int kb = 0; kb < Kb; ++kb) {
        uint32_t u;
        std::memcpy(&u, row + (kb << 7) + (lane << 2), 4);
        const bf16* xp = xrow + (kb << 7) + (lane << 2);
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int q0 = (int)((u >> (8 * i)) & 0xF);
            if (q0 >= 8) q0 -= 16;
            int q1 = (int)((u >> (8 * i + 4)) & 0xF);
            if (q1 >= 8) q1 -= 16;
            float xv = bf2f(xp[i]);
            s0 += q0 * xv;
            s1 += q1 * xv;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 += __shfl_down_sync(0xffffffffu, s0, o);
            s1 += __shfl_down_sync(0xffffffffu, s1, o);
        }
        float sc = scale[(size_t)(rp >> 6) * Kb + kb];
        if (lane == 0) {
            a0 += s0 * sc;
            a1 += s1 * sc;
        }
    }
    if (lane == 0) {
        y[(size_t)t * N + 2 * rp] = f2bf(a0);
        y[(size_t)t * N + 2 * rp + 1] = f2bf(a1);
    }
}

__global__ void k_fp8_gemv_mt(bf16* y, const bf16* x, const int32_t* idx, const uint8_t* w,
                              const float* scale, int N, int K, int T) {
    int gwarp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int t = blockIdx.y;
    if (gwarp >= N || t >= T) return;
    int n = gwarp;
    const bf16* xrow = x + (size_t)(idx ? idx[t] : t) * K;
    int Kb = K >> 7;
    float total = 0.f;
    for (int kb = 0; kb < Kb; ++kb) {
        uint32_t u = *reinterpret_cast<const uint32_t*>(w + (size_t)n * K + (kb << 7) + (lane << 2));
        half2 h01 = __nv_cvt_fp8x2_to_halfraw2((unsigned short)(u & 0xFFFFu), __NV_E4M3);
        half2 h23 = __nv_cvt_fp8x2_to_halfraw2((unsigned short)(u >> 16), __NV_E4M3);
        const bf16* xp = xrow + (kb << 7) + (lane << 2);
        float acc = __half2float(h01.x) * bf2f(xp[0]) + __half2float(h01.y) * bf2f(xp[1]) +
                    __half2float(h23.x) * bf2f(xp[2]) + __half2float(h23.y) * bf2f(xp[3]);
        acc = warp_reduce_sum(acc);
        if (lane == 0) total += acc * scale[(size_t)(n >> 7) * Kb + kb];
    }
    if (lane == 0) y[(size_t)t * N + n] = f2bf(total);
}

// dst[t] = src[idx[t]]  (bf16 rows)
__global__ void k_gather_rows(bf16* dst, const bf16* src, const int32_t* idx, int T, int H) {
    int t = blockIdx.y;
    if (t >= T) return;
    const bf16* s = src + (size_t)idx[t] * H;
    bf16* d = dst + (size_t)t * H;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H; i += blockDim.x * gridDim.x)
        d[i] = s[i];
}

__device__ __forceinline__ float block_reduce_max(float v, float* scratch) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    if (lane == 0) scratch[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? scratch[threadIdx.x] : -INFINITY;
    if (wid == 0) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (threadIdx.x == 0) scratch[0] = v;
    }
    __syncthreads();
    float r = scratch[0];
    __syncthreads();
    return r;
}

// Per-row INT8 quantization of BF16 activations (prefill W8A8 path).
__global__ void k_quant_act_i8_row(int8_t* q, float* scale, const bf16* x, int K) {
    __shared__ float sh[32];
    int m = blockIdx.x;
    const bf16* row = x + (size_t)m * K;
    float amax = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) amax = fmaxf(amax, fabsf(bf2f(row[k])));
    amax = block_reduce_max(amax, sh);
    float sc = fmaxf(amax / 127.f, 1e-8f);
    if (threadIdx.x == 0) scale[m] = sc;
    int8_t* qrow = q + (size_t)m * K;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        int v = __float2int_rn(bf2f(row[k]) / sc);
        qrow[k] = (int8_t)max(-127, min(127, v));
    }
}

// Epilogue: out = int32 accumulation * act_scale[row] * weight_scale[col]
__global__ void k_scale_i8_out(void* out, const int32_t* c32, const float* sa, const float* sb,
                               int M, int N, bool f32out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * N) return;
    int m = (int)(i / N), n = (int)(i % N);
    float v = (float)c32[i] * sa[m] * sb[n];
    if (f32out)
        static_cast<float*>(out)[i] = v;
    else
        static_cast<bf16*>(out)[i] = f2bf(v);
}

// Per-row symmetric INT8 quantization of a BF16 matrix (decode GEMV weights).
__global__ void k_quant_i8_row(int8_t* q, float* scale, const bf16* w, int N, int K) {
    __shared__ float sh[32];
    int n = blockIdx.x;
    const bf16* row = w + (size_t)n * K;
    float amax = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) amax = fmaxf(amax, fabsf(bf2f(row[k])));
    amax = block_reduce_max(amax, sh);
    float sc = fmaxf(amax / 127.f, 1e-8f);
    if (threadIdx.x == 0) scale[n] = sc;
    int8_t* qrow = q + (size_t)n * K;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        int v = __float2int_rn(bf2f(row[k]) / sc);
        qrow[k] = (int8_t)max(-127, min(127, v));
    }
}

__global__ void k_int8_gemv_bf16(bf16* y, const bf16* x, const int8_t* w, const float* scale, int N,
                                 int K) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    const int8_t* row = w + (size_t)warp * K;
    float acc = 0.f;
    for (int k = lane * 16; k < K; k += 32 * 16) {
        const int8_t* wp = row + k;
        const bf16* xp = x + k;
#pragma unroll
        for (int j = 0; j < 16; ++j) acc += (float)wp[j] * bf2f(xp[j]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = f2bf(acc * scale[warp]);
}

__global__ void k_int8_gemv_f32(float* y, const bf16* x, const int8_t* w, const float* scale, int N,
                                int K) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    const int8_t* row = w + (size_t)warp * K;
    float acc = 0.f;
    for (int k = lane * 16; k < K; k += 32 * 16) {
        const int8_t* wp = row + k;
        const bf16* xp = x + k;
#pragma unroll
        for (int j = 0; j < 16; ++j) acc += (float)wp[j] * bf2f(xp[j]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = acc * scale[warp];
}

// FP8 expert dequant (block [128,128] scales) to BF16 for tensor-core GEMM.
__global__ void k_dequant_fp8_block(bf16* dst, const uint8_t* w, const float* scale, int N,
                                    int K) {
    size_t total = (size_t)N * K;
    int Kb = K >> 7;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)blockDim.x * gridDim.x) {
        int n = (int)(i / K);
        int k = (int)(i % K);
        uint8_t b = w[i];
        float v;
        if ((b & 0x7F) == 0x7F)
            v = 0.f;  // NaN encoding guard
        else {
            __half h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
            v = __half2float(h);
        }
        dst[i] = f2bf(v * scale[(size_t)(n >> 7) * Kb + (k >> 7)]);
    }
}

// ---- NVFP4 helpers (E2M1 values, per-16 UE4M3 block scales) ----
// Packed layout: 2 consecutive K elements per byte (even k in the low nibble);
// block scales are row-major [rows][K/16] UE4M3 bytes; one FP32 global scale
// per tensor is folded into the epilogue (alpha = globalA * globalB).
__constant__ float c_e2m1[16] = {0.f,  0.5f,  1.f,  1.5f,  2.f,  3.f,  4.f,  6.f,
                                 -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__device__ __forceinline__ float e4m3f(uint8_t b) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(__half(h));
}

__global__ void k_amax_f32(float* out, const bf16* x, size_t n) {
    float m = 0.f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)blockDim.x * gridDim.x)
        m = fmaxf(m, fabsf(bf2f(x[i])));
    __shared__ float sh[32];
    m = block_reduce_max(m, sh);
    if (threadIdx.x == 0) atomicMax(reinterpret_cast<int*>(out), __float_as_int(m));
}

// a[0] holds the tensor amax on input; writes a[0] = amax/(6*448), a[1] = 1/s0.
__global__ void k_fp4_inv_scale(float* a) {
    float s0 = fmaxf(a[0] / (6.f * 448.f), 1e-30f);
    a[0] = s0;
    a[1] = 1.f / s0;
}

// BF16 rows -> NVFP4 packs + UE4M3 block scales; s0inv is 1/global-scale.
__global__ void k_quant_fp4_rows(uint8_t* q4, uint8_t* qs, const float* s0inv, const bf16* x,
                                 int K) {
    const int row = blockIdx.x;
    const float inv = *s0inv;
    const int KB = K >> 4;
    for (int kb = threadIdx.x; kb < KB; kb += blockDim.x) {
        const bf16* src = x + (size_t)row * K + (kb << 4);
        float bmax = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) bmax = fmaxf(bmax, fabsf(bf2f(src[j])));
        float sb = fminf(bmax * inv / 6.f, 448.f);
        uint8_t sb8 = __nv_cvt_float_to_fp8(sb, __NV_SATFINITE, __NV_E4M3);
        float sbq = e4m3f(sb8);
        qs[(size_t)row * KB + kb] = sb8;
        const float sc = sbq > 0.f ? inv / sbq : 0.f;
        uint8_t* dst = q4 + (size_t)row * (K >> 1) + (kb << 3);
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            uint8_t lo =
                __nv_cvt_float_to_fp4(bf2f(src[j]) * sc, __NV_E2M1, cudaRoundNearest) & 0xF;
            uint8_t hi =
                __nv_cvt_float_to_fp4(bf2f(src[j + 1]) * sc, __NV_E2M1, cudaRoundNearest) & 0xF;
            dst[j >> 1] = (uint8_t)(lo | (hi << 4));
        }
    }
}

__global__ void k_dequant_nvfp4(bf16* dst, const uint8_t* w, const uint8_t* s, const float* g,
                                int N, int K) {
    const float gs = *g;
    const size_t total = (size_t)N * K;
    const int Kh = K >> 1, Kb = K >> 4;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)blockDim.x * gridDim.x) {
        int n = (int)(i / K), k = (int)(i % K);
        uint8_t byte = w[(size_t)n * Kh + (k >> 1)];
        unsigned nib = (k & 1) ? (byte >> 4) : (byte & 15);
        dst[i] = f2bf(c_e2m1[nib] * e4m3f(s[(size_t)n * Kb + (k >> 4)]) * gs);
    }
}

struct Fp4Ptrs {
    const uint8_t* w[8];
    const uint8_t* s[8];
    const float* g[8];
};

// Decode GEMV: one warp per output row; lane covers 8 k-elements per step,
// which stays inside a single 16-element scale block.
__global__ void k_nvfp4_gemv(bf16* y, const bf16* x, const uint8_t* w, const uint8_t* s,
                             const float* g, int N, int K) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    const uint8_t* row = w + (size_t)warp * (K >> 1);
    const uint8_t* srow = s + (size_t)warp * (K >> 4);
    float acc = 0.f;
    for (int k = lane * 8; k < K; k += 256) {
        uint32_t u;
        std::memcpy(&u, row + (k >> 1), 4);
        const bf16* xp = x + k;
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a += c_e2m1[(u >> (4 * i)) & 0xF] * bf2f(xp[i]);
        acc += a * e4m3f(srow[k >> 4]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = f2bf(acc * (*g));
}

// Grouped decode variants: blockIdx.y selects the top-k expert (pointer arrays).
__global__ void k_nvfp4_gemv2_grouped(bf16* ya, bf16* yb, const bf16* x, Fp4Ptrs wa, Fp4Ptrs wb,
                                      int ne, int N, int K) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.y;
    if (j >= ne || warp >= N) return;
    float acc = 0.f, acc2 = 0.f;
    const uint8_t* row = wa.w[j] + (size_t)warp * (K >> 1);
    const uint8_t* srow = wa.s[j] + (size_t)warp * (K >> 4);
    const uint8_t* row2 = wb.w[j] + (size_t)warp * (K >> 1);
    const uint8_t* srow2 = wb.s[j] + (size_t)warp * (K >> 4);
    for (int k = lane * 8; k < K; k += 256) {
        uint32_t u, u2;
        std::memcpy(&u, row + (k >> 1), 4);
        std::memcpy(&u2, row2 + (k >> 1), 4);
        const bf16* xp = x + k;
        float a = 0.f, a2 = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float xv = bf2f(xp[i]);
            a += c_e2m1[(u >> (4 * i)) & 0xF] * xv;
            a2 += c_e2m1[(u2 >> (4 * i)) & 0xF] * xv;
        }
        acc += a * e4m3f(srow[k >> 4]);
        acc2 += a2 * e4m3f(srow2[k >> 4]);
    }
    acc = warp_reduce_sum(acc);
    acc2 = warp_reduce_sum(acc2);
    if (lane == 0) {
        ya[(size_t)j * N + warp] = f2bf(acc * (*wa.g[j]));
        yb[(size_t)j * N + warp] = f2bf(acc2 * (*wb.g[j]));
    }
}

__global__ void k_nvfp4_gemv_grouped(bf16* y, const bf16* x, Fp4Ptrs wp, int ne, int N, int K,
                                     int ldx) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.y;
    if (j >= ne || warp >= N) return;
    const bf16* xrow = x + (size_t)j * ldx;
    const uint8_t* row = wp.w[j] + (size_t)warp * (K >> 1);
    const uint8_t* srow = wp.s[j] + (size_t)warp * (K >> 4);
    float acc = 0.f;
    for (int k = lane * 8; k < K; k += 256) {
        uint32_t u;
        std::memcpy(&u, row + (k >> 1), 4);
        const bf16* xp = xrow + k;
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a += c_e2m1[(u >> (4 * i)) & 0xF] * bf2f(xp[i]);
        acc += a * e4m3f(srow[k >> 4]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[(size_t)j * N + warp] = f2bf(acc * (*wp.g[j]));
}

#if Q4_ENGINE_NVFP4_MMA
// Batched MoE prefill for NVFP4 experts (sm_120a). One launch covers every
// active expert of the layer: blockIdx.y = expert, blockIdx.x < 8 = gate
// n-super, >= 8 = up. A rows are token rows resolved through idx[e][m]
// (cached in dynamic smem); outputs are expert-local rows at base[e] + m.
__global__ void k_nvfp4_moe_gu(bf16* og, bf16* ou, const uint8_t* x4, const uint8_t* xs,
                               const float* s0a, const int32_t* idx, int lb,
                               const int32_t* cnt, const int32_t* base,
                               const uint8_t* const* wg, const uint8_t* const* sg,
                               const float* const* gg, const uint8_t* const* wu,
                               const uint8_t* const* su, const float* const* gu, int K, int ystride) {
    const int j = blockIdx.y;
    const int T = cnt[j];
    if (!T) return;
    extern __shared__ int32_t sidx[];
    const int32_t* jidx = idx + (size_t)j * lb;
    for (int i = threadIdx.x; i < lb; i += blockDim.x) sidx[i] = (i < T) ? jidx[i] : 0;
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int proj = blockIdx.x >> 3;
    const int n0 = (blockIdx.x & 7) * 64 + warp * 8;
    const int n = n0 + (lane >> 2);
    const uint8_t* b4 = (proj ? wu : wg)[j];
    const uint8_t* bs = (proj ? su : sg)[j];
    const float* gb = (proj ? gu : gg)[j];
    bf16* out = proj ? ou : og;
    const float alpha = (*s0a) * (*gb);
    const int KB = K >> 6;
    const uint8_t* brow = b4 + (size_t)n * (K >> 1);
    const uint8_t* bsrow = bs + (size_t)n * (K >> 4);
    const int kb4 = 4 * (lane & 3);
    const int nchunks = (T + 127) >> 7;
    const int tbase = base[j];
    for (int ch = 0; ch < nchunks; ++ch) {
        float acc[8][4] = {};
        const int mtile0 = ch * 8;
        for (int ks = 0; ks < KB; ++ks) {
            uint32_t b[2];
            b[0] = *reinterpret_cast<const uint32_t*>(brow + ks * 32 + kb4);
            b[1] = *reinterpret_cast<const uint32_t*>(brow + ks * 32 + kb4 + 16);
            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(bsrow + ks * 4);
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                const int mt = (mtile0 + mi) * 16;
                const int sfa_row = mt + 8 * (lane & 1) + (lane >> 2);
                const uint32_t sfa = *reinterpret_cast<const uint32_t*>(
                    xs + (size_t)sidx[sfa_row] * (K >> 4) + ks * 4);
                const uint8_t* arow = x4 + (size_t)sidx[mt + (lane >> 2)] * (K >> 1);
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(arow + ks * 32 + kb4);
                a[1] = *reinterpret_cast<const uint32_t*>(arow + (size_t)8 * (K >> 1) + ks * 32 +
                                                          kb4);
                a[2] = *reinterpret_cast<const uint32_t*>(arow + ks * 32 + kb4 + 16);
                a[3] = *reinterpret_cast<const uint32_t*>(arow + (size_t)8 * (K >> 1) + ks * 32 +
                                                          kb4 + 16);
                float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile(
                    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
                    "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, "
                    "{%14}, {%15,%16}, {%17}, {%18,%19};\n"
                    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                      "f"(acc[mi][0]), "f"(acc[mi][1]), "f"(acc[mi][2]), "f"(acc[mi][3]),
                      "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb),
                      "h"((uint16_t)0), "h"((uint16_t)0));
                acc[mi][0] = d0;
                acc[mi][1] = d1;
                acc[mi][2] = d2;
                acc[mi][3] = d3;
            }
        }
        const int col = 2 * (lane & 3);
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            const int r0 = (mtile0 + mi) * 16 + (lane >> 2);
            if (r0 < T) {
                out[(size_t)(tbase + r0) * ystride + n0 + col] = f2bf(acc[mi][0] * alpha);
                out[(size_t)(tbase + r0) * ystride + n0 + col + 1] = f2bf(acc[mi][1] * alpha);
            }
            if (r0 + 8 < T) {
                out[(size_t)(tbase + r0 + 8) * ystride + n0 + col] = f2bf(acc[mi][2] * alpha);
                out[(size_t)(tbase + r0 + 8) * ystride + n0 + col + 1] = f2bf(acc[mi][3] * alpha);
            }
        }
    }
}

// Batched down projection: A rows are expert-contiguous h4 rows at base[e]+m.
__global__ void k_nvfp4_moe_down(bf16* y, const uint8_t* h4, const uint8_t* hs, const float* s0h,
                                 const int32_t* cnt, const int32_t* base,
                                 const uint8_t* const* w, const uint8_t* const* s,
                                 const float* const* g, int N, int K, int ldy) {
    const int j = blockIdx.y;
    const int T = cnt[j];
    if (!T) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n0 = blockIdx.x * 64 + warp * 8;
    const int n = n0 + (lane >> 2);
    if (n >= N) return;
    const uint8_t* b4 = w[j];
    const uint8_t* bs = s[j];
    const float alpha = (*s0h) * (*g[j]);
    const int KB = K >> 6;
    const uint8_t* brow = b4 + (size_t)n * (K >> 1);
    const uint8_t* bsrow = bs + (size_t)n * (K >> 4);
    const int kb4 = 4 * (lane & 3);
    const int nchunks = (T + 127) >> 7;
    const int tbase = base[j];
    for (int ch = 0; ch < nchunks; ++ch) {
        float acc[8][4] = {};
        const int mtile0 = ch * 8;
        for (int ks = 0; ks < KB; ++ks) {
            uint32_t b[2];
            b[0] = *reinterpret_cast<const uint32_t*>(brow + ks * 32 + kb4);
            b[1] = *reinterpret_cast<const uint32_t*>(brow + ks * 32 + kb4 + 16);
            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(bsrow + ks * 4);
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                const int mt = (mtile0 + mi) * 16;
                const int arow = tbase + mt + (lane >> 2);
                const int sfa_row = tbase + mt + 8 * (lane & 1) + (lane >> 2);
                const uint32_t sfa =
                    *reinterpret_cast<const uint32_t*>(hs + (size_t)sfa_row * (K >> 4) + ks * 4);
                const uint8_t* ap = h4 + (size_t)arow * (K >> 1);
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(ap + ks * 32 + kb4);
                a[1] = *reinterpret_cast<const uint32_t*>(ap + (size_t)8 * (K >> 1) + ks * 32 +
                                                          kb4);
                a[2] = *reinterpret_cast<const uint32_t*>(ap + ks * 32 + kb4 + 16);
                a[3] = *reinterpret_cast<const uint32_t*>(ap + (size_t)8 * (K >> 1) + ks * 32 +
                                                          kb4 + 16);
                float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile(
                    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
                    "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, "
                    "{%14}, {%15,%16}, {%17}, {%18,%19};\n"
                    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                      "f"(acc[mi][0]), "f"(acc[mi][1]), "f"(acc[mi][2]), "f"(acc[mi][3]),
                      "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb),
                      "h"((uint16_t)0), "h"((uint16_t)0));
                acc[mi][0] = d0;
                acc[mi][1] = d1;
                acc[mi][2] = d2;
                acc[mi][3] = d3;
            }
        }
        const int col = n0 + 2 * (lane & 3);
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            const int r0 = (mtile0 + mi) * 16 + (lane >> 2);
            if (r0 < T) {
                y[(size_t)(tbase + r0) * ldy + col] = f2bf(acc[mi][0] * alpha);
                y[(size_t)(tbase + r0) * ldy + col + 1] = f2bf(acc[mi][1] * alpha);
            }
            if (r0 + 8 < T) {
                y[(size_t)(tbase + r0 + 8) * ldy + col] = f2bf(acc[mi][2] * alpha);
                y[(size_t)(tbase + r0 + 8) * ldy + col + 1] = f2bf(acc[mi][3] * alpha);
            }
        }
    }
}

// Deterministic routed-expert combine: dst[token] += sum_j w_j * y[roff_j] in
// fixed rank order (no atomics), then merge into the shared-expert output.
__global__ void k_nvfp4_moe_combine(bf16* dst, const bf16* y, const float* rw,
                                    const int32_t* roff, int H, int topk) {
    const int t = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= H) return;
    float acc = 0.f;
    for (int q = 0; q < topk; ++q)
        acc += rw[t * topk + q] * bf2f(y[(size_t)roff[t * topk + q] * H + col]);
    dst[(size_t)t * H + col] = f2bf(bf2f(dst[(size_t)t * H + col]) + acc);
}
#endif  // Q4_ENGINE_NVFP4_MMA

// Teacher-forced NLL per row (q4eval): nll[m] = logsumexp(row) - row[target[m]].
// The log-sum-exp accumulates in double; lds is the logical row stride (= vocab).
__device__ __forceinline__ double warp_reduce_sum_d(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__global__ void k_nll_rows(float* nll, const float* logits, const int32_t* targets, int V,
                           int lds) {
    __shared__ float shf[32];
    __shared__ double shd[32];
    int m = blockIdx.x;
    const float* row = logits + (size_t)m * lds;
    float mx = -INFINITY;
    for (int v = threadIdx.x; v < V; v += blockDim.x) mx = fmaxf(mx, row[v]);
    mx = block_reduce_max(mx, shf);
    double lsum = 0.0;
    for (int v = threadIdx.x; v < V; v += blockDim.x) lsum += exp((double)row[v] - (double)mx);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    lsum = warp_reduce_sum_d(lsum);
    if (lane == 0) shd[wid] = lsum;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        double s = (threadIdx.x < nw) ? shd[threadIdx.x] : 0.0;
        s = warp_reduce_sum_d(s);
        if (threadIdx.x == 0) nll[m] = (float)((double)mx + log(s) - (double)row[targets[m]]);
    }
}

// Unpack row-pair int4 expert weights into bf16 [N][K] for tensor-core GEMM.
__global__ void k_dequant_int4(bf16* dst, const uint8_t* w, const float* scale, int N, int K) {
    size_t total = (size_t)N * K;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)blockDim.x * gridDim.x) {
        int n = (int)(i / K);
        int k = (int)(i % K);
        uint8_t byte = w[(size_t)(n >> 1) * K + k];
        int nib = (n & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
        if (nib >= 8) nib -= 16;
        float sc = scale[(size_t)(n >> 7) * (K >> 7) + (k >> 7)];
        dst[i] = f2bf((float)nib * sc);
    }
}

// dst[idx[t]] += src[t] * wts[t]
__global__ void k_scatter_add_w(bf16* dst, const bf16* src, const int32_t* idx, const float* wts,
                                int T, int H) {
    int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H; i += blockDim.x * gridDim.x) {
        bf16* d = dst + (size_t)idx[t] * H + i;
        *d = f2bf(bf2f(*d) + bf2f(src[(size_t)t * H + i]) * wts[t]);
    }
}

// INT4 row-pair packed GEMV: byte [rp][k] = q(2rp,k) low | q(2rp+1,k) high nibble.
__device__ __forceinline__ void int4_rowpair_dot(const bf16* x, const uint8_t* w,
                                                 const float* scale, int rp, int K, int lane,
                                                 float& a0, float& a1) {
    const uint8_t* row = w + (size_t)rp * K;
    int Kb = K >> 7;
    a0 = 0.f;
    a1 = 0.f;
    for (int kb = 0; kb < Kb; ++kb) {
        uint32_t u;
        std::memcpy(&u, row + (kb << 7) + (lane << 2), 4);
        const bf16* xp = x + (kb << 7) + (lane << 2);
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int q0 = (int)((u >> (8 * i)) & 0xF);
            if (q0 >= 8) q0 -= 16;
            int q1 = (int)((u >> (8 * i + 4)) & 0xF);
            if (q1 >= 8) q1 -= 16;
            float xv = bf2f(xp[i]);
            s0 += q0 * xv;
            s1 += q1 * xv;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 += __shfl_down_sync(0xffffffffu, s0, o);
            s1 += __shfl_down_sync(0xffffffffu, s1, o);
        }
        float sc = scale[(size_t)(rp >> 6) * Kb + kb];
        if (lane == 0) {
            a0 += s0 * sc;
            a1 += s1 * sc;
        }
    }
}

__global__ void k_int4_gemv(bf16* y, const bf16* x, const uint8_t* w, const float* scale, int N,
                            int K) {
    int rp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (rp >= N / 2) return;
    float a0, a1;
    int4_rowpair_dot(x, w, scale, rp, K, lane, a0, a1);
    if (lane == 0) {
        y[2 * rp] = f2bf(a0);
        y[2 * rp + 1] = f2bf(a1);
    }
}

// Decode MoE: all top-k experts batched into one launch. Pointers are passed by value (top_k=8).
struct Int4Ptrs {
    const uint8_t* w[8];
    const float* s[8];
};

// gate and up projections share the same input rows: one launch for both.
__global__ void k_int4_gemv2_grouped(bf16* ya, bf16* yb, const bf16* x, Int4Ptrs wa, Int4Ptrs wb,
                                     int ne, int N, int K, int stride) {
    int e = blockIdx.y;
    int rp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (e >= ne || rp >= N / 2) return;
    float a0, a1, b0, b1;
    int4_rowpair_dot(x, wa.w[e], wa.s[e], rp, K, lane, a0, a1);
    int4_rowpair_dot(x, wb.w[e], wb.s[e], rp, K, lane, b0, b1);
    if (lane == 0) {
        size_t o = (size_t)e * stride + 2 * rp;
        ya[o] = f2bf(a0);
        ya[o + 1] = f2bf(a1);
        yb[o] = f2bf(b0);
        yb[o + 1] = f2bf(b1);
    }
}

// down projection: each expert has its own input row (swiglu output).
__global__ void k_int4_gemv_grouped(bf16* y, const bf16* x, Int4Ptrs wp, int ne, int N, int K,
                                    int x_stride, int y_stride) {
    int e = blockIdx.y;
    int rp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (e >= ne || rp >= N / 2) return;
    float a0, a1;
    int4_rowpair_dot(x + (size_t)e * x_stride, wp.w[e], wp.s[e], rp, K, lane, a0, a1);
    if (lane == 0) {
        size_t o = (size_t)e * y_stride + 2 * rp;
        y[o] = f2bf(a0);
        y[o + 1] = f2bf(a1);
    }
}

// Per-row int8 dequant (scale[N][1]); also accepts block scales via `nb`.
__global__ void k_dequant_i8(bf16* out, const int8_t* q, const float* scale, int N, int K, int nb) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)N * K) return;
    int n = (int)(i / K);
    int k = (int)(i % K);
    float s = (nb == K) ? scale[n] : scale[(size_t)n * nb + k / nb];
    out[i] = f2bf((float)q[i] * s);
}

__global__ void k_swiglu(bf16* out, const bf16* gate, const bf16* up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = f2bf(silu_f(bf2f(gate[i])) * bf2f(up[i]));
}

__global__ void k_add_scaled(bf16* dst, const bf16* src, float w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = f2bf(bf2f(dst[i]) + w * bf2f(src[i]));
}

// Accumulate top-k expert outputs in one launch; bf16 rounding per expert keeps the exact
// sequence of the per-expert k_add_scaled calls.
__global__ void k_add_scaled_grouped(bf16* dst, const bf16* src, const float* w, int ne, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float v = bf2f(dst[i]);
        for (int e = 0; e < ne; ++e) v = bf2f(f2bf(v + w[e] * bf2f(src[(size_t)e * n + i])));
        dst[i] = f2bf(v);
    }
}

__global__ void k_add2(bf16* dst, const bf16* a, const bf16* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = f2bf(bf2f(dst[i]) + bf2f(a[i]) + bf2f(b[i]));
}

__global__ void k_scale_silu(bf16* x, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = f2bf(silu_f(bf2f(x[i]) * scale));
}

__global__ void k_sigmoid_inplace(bf16* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = f2bf(1.f / (1.f + __expf(-bf2f(x[i]))));
}

__global__ void k_inject_act(float* x, int n, float hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = 2.f / (1.f + __expf(-x[i] / hc));
}

__global__ void k_mul_sigmoid(bf16* out, const bf16* gate, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = f2bf(bf2f(out[i]) * (1.f / (1.f + __expf(-bf2f(gate[i])))));
}

__global__ void k_scale_rows_sigmoid(bf16* dst, const float* gate, int rows, int D) {
    int r = blockIdx.y;
    float g = 1.f / (1.f + __expf(-gate[r]));
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < D; i += blockDim.x * gridDim.x)
        dst[(size_t)r * D + i] = f2bf(bf2f(dst[(size_t)r * D + i]) * g);
}

__global__ void k_hyper_mix(bf16* mixed, const bf16* hn, const bf16* mix, int H, int HC) {
    int t = blockIdx.x;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float s = 0.f;
        for (int g = 0; g < HC; ++g)
            s += bf2f(mix[(size_t)t * (HC * H) + g * H + d]) * bf2f(hn[(size_t)t * (HC * H) + g * H + d]);
        mixed[(size_t)t * H + d] = f2bf(s / (float)HC);
    }
}

__global__ void k_hyper_inject(bf16* h, const bf16* hyper, const bf16* block, const float* inj,
                               int H, int HC) {
    int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < HC * H; i += blockDim.x * gridDim.x) {
        int g = i / H, d = i % H;
        h[(size_t)t * (HC * H) + i] =
            f2bf(bf2f(hyper[(size_t)t * (HC * H) + i]) + bf2f(block[(size_t)t * H + d]) * inj[t * HC + g]);
    }
}

__global__ void k_ple_gate(bf16* gv, const bf16* key_n, const bf16* q_n, const bf16* val, int H,
                           int HC, float inv_sqrt_h) {
    __shared__ float sh[32];
    int t = blockIdx.y, g = blockIdx.x;
    const bf16* kp = key_n + (size_t)t * (HC * H) + g * H;
    const bf16* qp = q_n + (size_t)t * (HC * H) + g * H;
    float s = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) s += bf2f(kp[i]) * bf2f(qp[i]);
    s = block_reduce_sum(s, sh) * inv_sqrt_h;
    float a = fabsf(s);
    a = (a < 1e-6f) ? 1e-6f : a;
    float gate = sqrtf(a) * (s < 0.f ? -1.f : 1.f);
    float sg = 1.f / (1.f + __expf(-gate));
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        gv[(size_t)t * (HC * H) + g * H + i] = f2bf(sg * bf2f(val[(size_t)t * H + i]));
}

// ---------------------------------------------------------------------------
// cuBLAS helpers (row-major in/out)
// ---------------------------------------------------------------------------
static void mm_nt(cublasHandle_t h, int M, int N, int K, const bf16* A, int lda, const bf16* B,
                  int ldb, void* C, int ldc, bool f32out) {
    float alpha = 1.f, beta = 0.f;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF,
                                     ldb, A, CUDA_R_16BF, lda, &beta, C,
                                     f32out ? CUDA_R_32F : CUDA_R_16BF, ldc, CUBLAS_COMPUTE_32F,
                                     CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "mm_nt(%d,%d,%d) lda=%d ldb=%d ldc=%d -> %d (%s)\n", M, N, K, lda, ldb,
                     ldc, (int)st, cublasGetStatusString(st));
        std::abort();
    }
}

static void mm_nn_f32(cublasHandle_t h, int M, int N, int K, const bf16* A, int lda, const bf16* B,
                      int ldb, float* C, int ldc) {
    float alpha = 1.f, beta = 0.f;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF,
                                     ldb, A, CUDA_R_16BF, lda, &beta, C, CUDA_R_32F, ldc,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "mm_nn_f32(%d,%d,%d) lda=%d ldb=%d ldc=%d -> %d (%s)\n", M, N, K, lda,
                     ldb, ldc, (int)st, cublasGetStatusString(st));
        std::abort();
    }
}

static void mm_nn(cublasHandle_t h, int M, int N, int K, const bf16* A, int lda, const bf16* B,
                  int ldb, bf16* C, int ldc) {
    float alpha = 1.f, beta = 0.f;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF,
                                     ldb, A, CUDA_R_16BF, lda, &beta, C, CUDA_R_16BF, ldc,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "mm_nn(%d,%d,%d) lda=%d ldb=%d ldc=%d -> %d (%s)\n", M, N, K, lda, ldb,
                     ldc, (int)st, cublasGetStatusString(st));
        std::abort();
    }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// image preprocessing (Qwen2VL smart resize + bilinear resize + block-major patches)
// ---------------------------------------------------------------------------
static bool read_image_rgb(const std::string& path, int& out_w, int& out_h,
                           std::vector<float>& rgb) {
    int w = 0, h = 0, c = 0;
    unsigned char* data = stbi_load(path.c_str(), &w, &h, &c, 3);
    if (!data) return false;
    rgb.resize((size_t)w * h * 3);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = (float)data[i] / 127.5f - 1.0f;
    stbi_image_free(data);
    out_w = w;
    out_h = h;
    return true;
}

static void smart_resize(int h, int w, int& hb, int& wb, int64_t max_pixels) {
    const int factor = 32;
    const int64_t min_pixels = 65536;
    hb = std::max(factor, (int)(std::lround((double)h / factor) * factor));
    wb = std::max(factor, (int)(std::lround((double)w / factor) * factor));
    if ((int64_t)hb * wb > max_pixels) {
        double beta = std::sqrt((double)h * w / (double)max_pixels);
        hb = std::max(factor, (int)(std::floor(h / beta / factor) * factor));
        wb = std::max(factor, (int)(std::floor(w / beta / factor) * factor));
    } else if ((int64_t)hb * wb < min_pixels) {
        double beta = std::sqrt((double)min_pixels / ((double)h * w));
        hb = std::max(factor, (int)(std::ceil(h * beta / factor) * factor));
        wb = std::max(factor, (int)(std::ceil(w * beta / factor) * factor));
    }
}

static void resize_bilinear3(const std::vector<float>& src, int sw, int sh, std::vector<float>& dst,
                             int dw, int dh) {
    dst.resize((size_t)dw * dh * 3);
    for (int y = 0; y < dh; ++y) {
        float sy = (sh > 1) ? y * (sh - 1.0f) / (dh - 1) : 0.f;
        int y0 = (int)std::floor(sy);
        int y1 = std::min(y0 + 1, sh - 1);
        float wy = sy - y0;
        for (int x = 0; x < dw; ++x) {
            float sx = (sw > 1) ? x * (sw - 1.0f) / (dw - 1) : 0.f;
            int x0 = (int)std::floor(sx);
            int x1 = std::min(x0 + 1, sw - 1);
            float wx = sx - x0;
            for (int c = 0; c < 3; ++c) {
                float v00 = src[((size_t)y0 * sw + x0) * 3 + c];
                float v01 = src[((size_t)y0 * sw + x1) * 3 + c];
                float v10 = src[((size_t)y1 * sw + x0) * 3 + c];
                float v11 = src[((size_t)y1 * sw + x1) * 3 + c];
                float v0 = v00 + (v01 - v00) * wx;
                float v1 = v10 + (v11 - v10) * wx;
                dst[((size_t)y * dw + x) * 3 + c] = v0 + (v1 - v0) * wy;
            }
        }
    }
}

// expert weight cache (VRAM LRU, FP8 blocks uploaded as-is)
// ---------------------------------------------------------------------------
struct ExpertCache {
    static constexpr size_t kProjBytes = 1u << 20;  // FP8 projection size (1MB)
    size_t slot_bytes = 3 * kProjBytes + 4096;
    size_t proj_bytes = kProjBytes;
    size_t scales_off = 3 * kProjBytes;
    size_t scale_stride = 256;  // bytes per projection scale block
    bool int4 = false;
    int n_slots = 0;
    uint8_t* arena = nullptr;  // n_slots * slot_bytes
    std::vector<int> keys;
    std::vector<uint64_t> tick;
    std::unordered_map<int, int> map;
    uint64_t clock = 0;
    uint64_t hits = 0, misses = 0;

    void init(size_t bytes, int mode) {
        int4 = (mode == 1);
        if (int4) {
            slot_bytes = 1576960;  // 3*512KB packs + 768B scales, 4096-aligned
            proj_bytes = 524288;
            scales_off = 1572864;
            scale_stride = 256;
        } else if (mode == 0) {
            slot_bytes = 3149824;  // 3x1MB FP8 + 3x256B scales, 4096-aligned
            proj_bytes = 1048576;
            scales_off = 3145728;
            scale_stride = 256;
        } else if (mode == 3) {
            // NVFP4: 3x512KB packs + 3x64KB ue4m3 scales + 3 f32 globals.
            slot_bytes = 1773568;
            proj_bytes = 524288;
            scales_off = 1572864;
            scale_stride = 65536;
        } else {
            slot_bytes = 3 * kProjBytes + 4096;
            proj_bytes = kProjBytes;
            scales_off = 3 * kProjBytes;
            scale_stride = 256;
        }
        int slots = (int)(bytes / slot_bytes);
        if (slots < 8) slots = 8;
        n_slots = slots;
        CU_CHECK(cudaMalloc((void**)&arena, (size_t)n_slots * slot_bytes));
        keys.assign(n_slots, -1);
        tick.assign(n_slots, 0);
        map.reserve(n_slots * 2);
    }
    uint8_t* wptr(int slot, int proj) const {
        return arena + (size_t)slot * slot_bytes + (size_t)proj * proj_bytes;
    }
    float* sptr(int slot, int proj) const {
        return reinterpret_cast<float*>(arena + (size_t)slot * slot_bytes + scales_off +
                                        (size_t)proj * scale_stride);
    }
    // NVFP4 scale bytes (ue4m3) and per-projection f32 global scale.
    uint8_t* sbptr(int slot, int proj) const {
        return arena + (size_t)slot * slot_bytes + scales_off + (size_t)proj * scale_stride;
    }
    float* gptr(int slot, int proj) const {
        return reinterpret_cast<float*>(arena + (size_t)slot * slot_bytes + scales_off +
                                        3 * scale_stride + (size_t)proj * 4);
    }
    int find(int key) {
        auto it = map.find(key);
        if (it == map.end()) return -1;
        tick[it->second] = ++clock;
        ++hits;
        return it->second;
    }
    // Returns a slot for `key` (evicting the LRU entry). Caller must fill it.
    int allocate(int key) {
        ++misses;
        int slot = -1;
        for (int i = 0; i < n_slots; ++i) {
            if (keys[i] < 0) { slot = i; break; }
        }
        if (slot < 0) {
            uint64_t best = UINT64_MAX;
            for (int i = 0; i < n_slots; ++i) {
                if (tick[i] < best) { best = tick[i]; slot = i; }
            }
            map.erase(keys[slot]);
        }
        keys[slot] = key;
        tick[slot] = ++clock;
        map[key] = slot;
        return slot;
    }
};


// Pinned-host full-context snapshot used for KV prefix reuse.
struct Qwen4Engine::ContextSnapshot {
    struct Blob {
        void* p = nullptr;
        size_t bytes = 0;
    };
    int pos = 0;
    int rope_next = 0;
    int64_t eos_pos = -1;
    int64_t hist[2] = {kEosTokenId, kEosTokenId};
    std::vector<Blob> kv_k, kv_v;
    Blob gdn, conv, ple_conv;
    std::vector<float> logits;
    size_t total = 0;

    ~ContextSnapshot() {
        for (auto* list : {&kv_k, &kv_v}) {
            for (auto& b : *list)
                if (b.p) cudaFreeHost(b.p);
        }
        for (auto* b : {&gdn, &conv, &ple_conv})
            if (b->p) cudaFreeHost(b->p);
    }
};

// Dynamically grown KV buffer (doubling); no upfront context allocation.
struct GrowKv {
    bf16* k = nullptr;
    bf16* v = nullptr;
    size_t cap = 0;  // tokens
};

struct EngineConfig {
    int hidden = 2048, hc = 4, hc_low = 256;
    int layers = 40;
    std::vector<bool> full;  // per layer
    int ple_layer = 1;
    int n_experts = 256, top_k = 8, moe_inter = 512;
    int gdn_kh = 16, gdn_vh = 32, gdn_hd = 128, conv_k = 4;
    int heads = 16, kv_heads = 2, head_dim = 256, rope_dim = 64;
    float theta = 1e7f, eps = 1e-6f;
    int vocab = 248320;
};

struct Qwen4Engine::Impl {
    Options opts;
    TensorStore store;
    NgramSpec nspec;
    EngineConfig cfg;
    cublasHandle_t cublas;
    cudaStream_t stream;

    struct Q8W {
        int8_t* q = nullptr;
        float* s = nullptr;
        int N = 0, K = 0;
    };
    bf16* tok_embed = nullptr;
    Q8W lm_head;
    struct GdnW { Q8W qkv, z, b, a, out; bf16 *conv, *norm, *alog, *dt; };
    struct AttnW { Q8W q, k, v, o; bf16 *qn, *kn; };
    struct HyperW { bf16* norm; Q8W down, up, inject; };
    struct MoeW { Q8W r, sg, su, sd, sgate; };
    struct PleW { Q8W key, val; bf16 *conv, *nk, *nq, *nc; };
    struct LayerW { bool is_full; GdnW g; AttnW a; HyperW h1, h2; MoeW m; };
    std::vector<LayerW> layers;
    PleW ple;
    HyperW mixer;

    // device buffers
    int maxS, maxCtx;
    int32_t* d_ids = nullptr;
    bf16 *d_h = nullptr, *d_hyper = nullptr, *d_hn = nullptr, *d_mix = nullptr, *d_mixed = nullptr,
         *d_block = nullptr, *d_qg = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr,
         *d_o = nullptr, *d_gate = nullptr, *d_qkv = nullptr, *d_convout = nullptr,
         *d_z = nullptr, *d_b = nullptr, *d_a = nullptr, *d_lr = nullptr, *d_ple_emb = nullptr,
         *d_pk = nullptr, *d_pq = nullptr, *d_gv = nullptr, *d_normconv = nullptr,
         *d_sg = nullptr, *d_su = nullptr, *d_sh = nullptr, *d_moe = nullptr,
         *d_final = nullptr, *d_exp_gate = nullptr, *d_exp_up = nullptr, *d_exp_h = nullptr,
         *d_exp_y = nullptr, *d_b1 = nullptr, *d_b2 = nullptr;
    int32_t* d_grp_idx = nullptr;  // [256][maxS] token indices per expert
    float* d_grp_w = nullptr;      // [256][maxS] routing weights per expert
    bf16 *d_mt_a = nullptr, *d_mt_b = nullptr, *d_mt_y = nullptr;  // packed prefill scratch
    bf16* d_dqw = nullptr;
    size_t dqw_cap = 0;
    int8_t* d_qa = nullptr;
    float* d_sa = nullptr;
    int32_t* d_c32 = nullptr;
    size_t qa_cap = 0, c32_cap = 0;
    bool int8_gemm_ok = true;
    bf16 *d_mt_x = nullptr;                                        // gathered token rows [maxS][H]
    bf16 *d_dqA = nullptr, *d_dqB = nullptr;                       // dequantized expert scratch
    float *d_router = nullptr, *d_sgate = nullptr, *d_inj = nullptr, *d_gdn_g = nullptr,
          *d_gdn_beta = nullptr, *d_scores = nullptr, *d_logits = nullptr;
    bf16* d_p = nullptr;
    size_t scores_cap = 0;  // floats
    size_t p_cap = 0;       // bf16 elems
    std::vector<GrowKv> kv_;
    float* d_gdn_state = nullptr;
    float* d_conv_state = nullptr;
    float* d_ple_conv_state = nullptr;

    std::vector<float> last_logits;
    std::vector<float> host_router;
    std::vector<bf16> host_ple;
    std::string dump_dir;
    int dbg_layer = -1;
    int dbg_block = 0;
    int32_t* d_pos3 = nullptr;          // [3][maxS] mRoPE positions for the current chunk
    const int32_t* pos_ptr = nullptr;   // per-chunk positions (or null -> scalar)
    int pos_scalar = 0;
    int rope_next = 0;                  // next mRoPE position for decode

    // ---- teacher-forced scoring (q4eval) ----
    static constexpr int kEvalSlice = 128;  // lm_head rows per slice (multiple of 4)
    int32_t* d_targets = nullptr;           // [maxS] next-token ids for the current chunk
    float* d_nll = nullptr;                 // [maxS] per-position NLL
    float* d_lm_out = nullptr;              // [kEvalSlice][vocab] f32 lm_head slice (lazy)

    // ---- NVFP4 prefill scratch ----
    uint8_t *d_x4 = nullptr, *d_xs = nullptr;    // quantized activations [maxS][H/2], [maxS][H/16]
    float* d_amax = nullptr;                     // [4] act {s0, 1/s0}, swiglu {s0, 1/s0}
    // batched MoE prefill: expert-local rows [S*topk][...] + per-layer bookkeeping
    bf16 *d_bgu = nullptr, *d_bup = nullptr, *d_bdwn = nullptr;
    uint8_t *d_bh4 = nullptr, *d_bhs = nullptr;
    int32_t *d_cnt = nullptr, *d_base = nullptr, *d_roff = nullptr;
    float* d_rw = nullptr;
    uint8_t *d_pwg = nullptr, *d_psg = nullptr, *d_pwu = nullptr, *d_psu = nullptr,
            *d_pwd = nullptr, *d_psd = nullptr;  // per-expert weight/scale pointer arrays
    float *d_pgg = nullptr, *d_pgu = nullptr, *d_pgd = nullptr;  // per-expert global arrays

    // ---- vision tower ----
    struct VBlockW {
        bf16 *ln1w, *ln1b, *ln2w, *ln2b, *qkvw, *qkvb, *pow_, *pob, *fc1w, *fc1b, *fc2w, *fc2b;
    };
    struct VisionW {
        bf16 *pw = nullptr, *pb = nullptr, *posemb = nullptr;
        bf16 *mlnw = nullptr, *mlnb = nullptr, *mfc1w = nullptr, *mfc1b = nullptr, *mfc2w = nullptr,
             *mfc2b = nullptr;
        std::vector<VBlockW> blocks;
        bool loaded = false;
    };
    VisionW vw;
    static constexpr int kVisionDim = 1152, kVisionHeads = 16, kVisionInter = 4304,
                         kVisionDepth = 27, kVisionPatch = 16, kVisionMerge = 2,
                         kVisionOut = 2048, kVisionPosGrid = 48;
    int img_hp = 0, img_wp = 0, img_tokens = 0, img_feat_off = 0;
    bf16* d_img_feat = nullptr;
    size_t img_feat_rows = 0;
    int32_t* d_vidx = nullptr;
    float* d_vwgt = nullptr;
    int32_t* d_vh = nullptr;
    int32_t* d_vw = nullptr;
    bf16 *d_vpat = nullptr, *d_vx = nullptr, *d_vb1 = nullptr, *d_vb2 = nullptr, *d_vqg = nullptr,
         *d_vq = nullptr, *d_vk = nullptr, *d_vv = nullptr, *d_vo = nullptr, *d_vmlp = nullptr;
    float* d_vof32 = nullptr;
    size_t vcapP = 0;
    std::vector<bf16> host_dump;
    bool time_it = false, no_gemv = false;
    cudaEvent_t ev_a = nullptr, ev_b = nullptr, ev_c = nullptr;
    double t_layers = 0, t_tail = 0;
    double t_stage_cpu = 0; int stat_miss = 0, stat_lookup = 0;
    ExpertCache exp_cache;
    bool use_int4 = false;
    bool use_fp8 = false;
    bool use_nvfp4 = false;
    bool nvfp4_mma = (Q4_ENGINE_NVFP4_MMA != 0);  // native FP4 tensor-core path
    int int4_stride = 0;  // expert blob stride for the active source
    std::shared_ptr<MappedFile> int4_file;
    uint8_t* h_stage = nullptr;  // pinned staging (4 slots)
    int pos = 0;
    int64_t eos_pos = -1;
    int64_t hist[2] = {kEosTokenId, kEosTokenId};

    Impl(const Options& o) : opts(o) {
        store.open(o.model_dir);
        nspec = NgramSpec::from_store(store);
        parse_config();
        CUBLAS_CHECK(cublasCreate(&cublas));
        CU_CHECK(cudaStreamCreate(&stream));
        CUBLAS_CHECK(cublasSetStream(cublas, stream));
        allocate();
        load_weights();
        // Prefer the int4 derived cache when available.
        use_int4 = false;
        use_fp8 = false;
        use_nvfp4 = false;
        int4_stride = 1576960;
        std::filesystem::path fp8_bin = std::filesystem::path(opts.model_dir) / "experts_fp8.bin";
        std::filesystem::path nv4_bin =
            std::filesystem::path(opts.model_dir) / "experts_nvfp4.bin";
        bool want_nv4 = (opts.expert_source == "nvfp4");
        if (want_nv4 && !std::filesystem::exists(nv4_bin))
            throw std::runtime_error(
                "expert_source=\"nvfp4\" requires " + nv4_bin.string() +
                " (generate it with tools/quantize_experts_nvfp4.py)");
        if (want_nv4 && (opts.max_prefill % 128) != 0)
            throw std::runtime_error(
                "expert_source=\"nvfp4\" requires a prefill chunk that is a multiple of 128");
        bool want_fp8 = (opts.expert_source == "fp8");
        if (want_fp8 && !std::filesystem::exists(fp8_bin))
            throw std::runtime_error("expert_source=\"fp8\" requires " + fp8_bin.string() +
                                     " (generate it with tools/pack_experts_fp8.py)");
        if (want_nv4) {
            int4_stride = 1773568;
            int4_file = MappedFile::open(nv4_bin);
            use_nvfp4 = true;
        } else if (want_fp8) {
            int4_stride = 3149824;
            int4_file = MappedFile::open(fp8_bin);
            use_fp8 = true;
        } else if (opts.use_int4) {
            std::filesystem::path bin;
            if (store.is_q4e()) {
                bin = std::filesystem::path(opts.model_dir) / "experts.bin";
                int4_stride = store.q4e_meta().at("experts").at("stride").get<int>();
            } else {
                std::filesystem::path meta = std::filesystem::path(opts.model_dir) / "int4" /
                                             "experts_int4.bin.json";
                bin = std::filesystem::path(opts.model_dir) / "int4" / "experts_int4.bin";
                if (std::filesystem::exists(meta)) {
                    std::ifstream f(meta);
                    nlohmann::json j = nlohmann::json::parse(f);
                    int4_stride = j.at("stride").get<int>();
                }
            }
            if (std::filesystem::exists(bin)) {
                int4_file = MappedFile::open(bin);
                use_int4 = true;
            }
        }
        exp_cache.init((size_t)std::max(1, opts.expert_cache_gb) * 1024 * 1024 * 1024,
                       use_nvfp4 ? 3 : (use_fp8 ? 0 : (use_int4 ? 1 : 2)));
        CU_CHECK(cudaHostAlloc((void**)&h_stage, (ExpertCache::kProjBytes * 3 + 4096) * 4,
                               cudaHostAllocDefault));
        CU_CHECK(cudaFuncSetAttribute(k_gdn_recurrent, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      68000));
        time_it = std::getenv("Q4_TIME") != nullptr;
        no_gemv = std::getenv("Q4_NO_GEMV") != nullptr;
        if (std::getenv("Q4_NVFP4_NOMMA")) nvfp4_mma = false;
        if (use_nvfp4 && !nvfp4_mma && opts.verbose)
            std::fprintf(stderr,
                         "[engine] nvfp4: built without sm_120a FP4 MMA (or Q4_NVFP4_NOMMA); "
                         "using dequant -> BF16 GEMM\n");
        if (use_nvfp4 && nvfp4_mma && opts.verbose)
            std::fprintf(stderr, "[engine] nvfp4 experts: native FP4 tensor-core prefill\n");
        if (time_it) {
            cudaEventCreate(&ev_a);
            cudaEventCreate(&ev_b);
            cudaEventCreate(&ev_c);
        }
        last_logits.assign(cfg.vocab, 0.f);
        if (opts.verbose) {
            size_t freemem = 0, totalmem = 0;
            cudaMemGetInfo(&freemem, &totalmem);
            std::fprintf(stderr,
                         "[engine] VRAM: %.2f/%.2f GiB free | expert cache %d slots x %.2f MB (%s)\n",
                         freemem / 1073741824.0, totalmem / 1073741824.0, exp_cache.n_slots,
                         exp_cache.slot_bytes / 1e6,
                         use_nvfp4 ? "nvfp4" : (use_int4 ? "int4" : "fp8"));
        }
    }

    ~Impl() {
        if (opts.verbose && (exp_cache.hits + exp_cache.misses) > 0) {
            double hr = 100.0 * exp_cache.hits / (exp_cache.hits + exp_cache.misses);
            std::fprintf(stderr, "[engine] expert cache: %llu hits / %llu lookups (%.1f%%), %d slots\n",
                         (unsigned long long)exp_cache.hits,
                         (unsigned long long)(exp_cache.hits + exp_cache.misses), hr, exp_cache.n_slots);
        }
    }

    void parse_config() {
        const auto& t = store.config().at("text_config");
        cfg.hidden = t.at("hidden_size");
        cfg.hc = t.at("hc_count");
        cfg.hc_low = t.at("hc_lowrank");
        cfg.layers = t.at("num_hidden_layers");
        cfg.n_experts = t.at("num_experts");
        cfg.top_k = t.at("num_experts_per_tok");
        cfg.moe_inter = t.at("moe_intermediate_size");
        cfg.heads = t.at("num_attention_heads");
        cfg.kv_heads = t.at("num_key_value_heads");
        cfg.head_dim = t.at("head_dim");
        cfg.rope_dim = (int)std::lround(cfg.head_dim * t.at("partial_rotary_factor").get<double>());
        cfg.theta = t.at("rope_parameters").at("rope_theta");
        cfg.eps = t.at("rms_norm_eps");
        cfg.vocab = t.at("vocab_size");
        auto lt = t.at("layer_types");
        cfg.full.resize(cfg.layers);
        for (int i = 0; i < cfg.layers; ++i) cfg.full[i] = (lt[i] == "full_attention");
        cfg.ple_layer = (int)t.at("ple_layer_ids").at(0) - 1;
        if (opts.verbose)
            std::fprintf(stderr, "[engine] ple_layer=%d full_layers=%d\n", cfg.ple_layer,
                         (int)std::count(cfg.full.begin(), cfg.full.end(), true));
    }

    bf16* load_bf16(const std::string& name, size_t* bytes = nullptr) {
        const auto& ti = store.info(name);
        if (ti.dtype == DType::I8) {
            const std::string sname = name + "#scale";
            const auto& ts = store.info(sname);
            int N = (int)ti.shape[0], K = (int)ti.shape[1];
            int nb = (ts.shape[1] == 1) ? K : K / (int)ts.shape[1];
            int8_t* dq = nullptr;
            float* ds = nullptr;
            bf16* out = nullptr;
            CU_CHECK(cudaMalloc((void**)&dq, ti.nbytes));
            CU_CHECK(cudaMalloc((void**)&ds, ts.nbytes));
            CU_CHECK(cudaMalloc((void**)&out, (size_t)N * K * 2));
            CU_CHECK(cudaMemcpyAsync(dq, store.data(name), ti.nbytes, cudaMemcpyHostToDevice, stream));
            CU_CHECK(cudaMemcpyAsync(ds, store.data(sname), ts.nbytes, cudaMemcpyHostToDevice, stream));
            size_t total = (size_t)N * K;
            k_dequant_i8<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(out, dq, ds, N, K, nb);
            CU_CHECK(cudaStreamSynchronize(stream));
            cudaFree(dq);
            cudaFree(ds);
            if (bytes) *bytes += (size_t)N * K * 2;
            return out;
        }
        if (ti.dtype != DType::BF16)
            throw std::runtime_error("expected BF16/I8 for " + name + " got " + dtype_name(ti.dtype));
        void* p = nullptr;
        CU_CHECK(cudaMalloc(&p, ti.nbytes));
        CU_CHECK(cudaMemcpy(p, store.data(name), ti.nbytes, cudaMemcpyHostToDevice));
        if (bytes) *bytes += ti.nbytes;
        return static_cast<bf16*>(p);
    }

    Q8W load_q8(const std::string& name, size_t* bytes = nullptr) {
        const auto& ti = store.info(name);
        int N = (int)ti.shape[0], K = (int)ti.shape[1];
        Q8W w;
        w.N = N;
        w.K = K;
        if (ti.dtype == DType::I8) {
            const std::string sname = name + "#scale";
            const auto& ts = store.info(sname);
            CU_CHECK(cudaMalloc((void**)&w.q, (size_t)N * K));
            CU_CHECK(cudaMalloc((void**)&w.s, ts.nbytes));
            CU_CHECK(cudaMemcpyAsync(w.q, store.data(name), (size_t)N * K,
                                     cudaMemcpyHostToDevice, stream));
            CU_CHECK(cudaMemcpyAsync(w.s, store.data(sname), ts.nbytes,
                                     cudaMemcpyHostToDevice, stream));
            CU_CHECK(cudaStreamSynchronize(stream));
            if (bytes) *bytes += (size_t)N * K + ts.nbytes;
            return w;
        }
        bf16* tmp = load_bf16(name, nullptr);
        CU_CHECK(cudaMalloc((void**)&w.q, (size_t)N * K));
        CU_CHECK(cudaMalloc((void**)&w.s, (size_t)N * 4));
        k_quant_i8_row<<<N, 256, 0, stream>>>(w.q, w.s, tmp, N, K);
        CU_CHECK(cudaStreamSynchronize(stream));
        cudaFree(tmp);
        if (bytes) *bytes += (size_t)N * K + (size_t)N * 4;
        return w;
    }

    void load_weights() {
        size_t total = 0;
        tok_embed = load_bf16("model.language_model.embed_tokens.weight", &total);
        lm_head = load_q8("lm_head.weight", &total);
        const std::string lp = "model.language_model.layers.";
        layers.resize(cfg.layers);
        for (int i = 0; i < cfg.layers; ++i) {
            auto& L = layers[i];
            const std::string p = lp + std::to_string(i) + ".";
            L.is_full = cfg.full[i];
            if (L.is_full) {
                L.a.q = load_q8(p + "self_attn.q_proj.weight", &total);
                L.a.k = load_q8(p + "self_attn.k_proj.weight", &total);
                L.a.v = load_q8(p + "self_attn.v_proj.weight", &total);
                L.a.o = load_q8(p + "self_attn.o_proj.weight", &total);
                L.a.qn = load_bf16(p + "self_attn.q_norm.weight", &total);
                L.a.kn = load_bf16(p + "self_attn.k_norm.weight", &total);
            } else {
                L.g.qkv = load_q8(p + "linear_attn.in_proj_qkv.weight", &total);
                L.g.z = load_q8(p + "linear_attn.in_proj_z.weight", &total);
                L.g.b = load_q8(p + "linear_attn.in_proj_b.weight", &total);
                L.g.a = load_q8(p + "linear_attn.in_proj_a.weight", &total);
                L.g.conv = load_bf16(p + "linear_attn.conv1d.weight", &total);
                L.g.out = load_q8(p + "linear_attn.out_proj.weight", &total);
                L.g.norm = load_bf16(p + "linear_attn.norm.weight", &total);
                L.g.alog = load_bf16(p + "linear_attn.A_log", &total);
                L.g.dt = load_bf16(p + "linear_attn.dt_bias", &total);
            }
            L.h1.norm = load_bf16(p + "attn_hyper_connection.hc_norm.weight", &total);
            L.h1.down = load_q8(p + "attn_hyper_connection.input_mix_weight_down.weight", &total);
            L.h1.up = load_q8(p + "attn_hyper_connection.input_mix_weight_up.weight", &total);
            L.h1.inject = load_q8(p + "attn_hyper_connection.block_inject_weight.weight", &total);
            L.h2.norm = load_bf16(p + "mlp_hyper_connection.hc_norm.weight", &total);
            L.h2.down = load_q8(p + "mlp_hyper_connection.input_mix_weight_down.weight", &total);
            L.h2.up = load_q8(p + "mlp_hyper_connection.input_mix_weight_up.weight", &total);
            L.h2.inject = load_q8(p + "mlp_hyper_connection.block_inject_weight.weight", &total);
            L.m.r = load_q8(p + "mlp.gate.weight", &total);
            L.m.sg = load_q8(p + "mlp.shared_expert.gate_proj.weight", &total);
            L.m.su = load_q8(p + "mlp.shared_expert.up_proj.weight", &total);
            L.m.sd = load_q8(p + "mlp.shared_expert.down_proj.weight", &total);
            L.m.sgate = load_q8(p + "mlp.shared_expert_gate.weight", &total);
        }
        const std::string pp = lp + std::to_string(cfg.ple_layer) + ".ple.";
        ple.key = load_q8(pp + "key_proj.weight", &total);
        ple.val = load_q8(pp + "value_proj.weight", &total);
        ple.conv = load_bf16(pp + "conv1d.weight", &total);
        ple.nk = load_bf16(pp + "norm_key.weight", &total);
        ple.nq = load_bf16(pp + "norm_query.weight", &total);
        ple.nc = load_bf16(pp + "norm_conv.weight", &total);
        mixer.norm = load_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", &total);
        mixer.down =
            load_q8("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", &total);
        mixer.up =
            load_q8("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", &total);
        if (opts.verbose)
            std::fprintf(stderr, "[engine] core weights loaded: %.3f GB\n", total / 1e9);
    }

    void allocate() {
        maxS = opts.max_prefill;
        maxCtx = opts.max_ctx;
        const int H = cfg.hidden, HC = cfg.hc, HX = H * HC;
        auto alloc = [](auto** p, size_t n, size_t esz) {
            CU_CHECK(cudaMalloc((void**)p, n * esz));
        };
        alloc(&d_ids, maxS, sizeof(int32_t));
        alloc(&d_pos3, (size_t)maxS * 3, sizeof(int32_t));
        alloc(&d_h, (size_t)maxS * HX, 2);
        alloc(&d_hyper, (size_t)maxS * HX, 2);
        alloc(&d_hn, (size_t)maxS * HX, 2);
        alloc(&d_mix, (size_t)maxS * HX, 2);
        alloc(&d_b1, (size_t)maxS * HX, 2);
        alloc(&d_b2, (size_t)maxS * HX, 2);
        alloc(&d_mixed, (size_t)maxS * H, 2);
        alloc(&d_block, (size_t)maxS * H, 2);
        alloc(&d_qg, (size_t)maxS * 8192, 2);
        alloc(&d_q, (size_t)maxS * 4096, 2);
        alloc(&d_k, (size_t)maxS * 512, 2);
        alloc(&d_v, (size_t)maxS * 512, 2);
        alloc(&d_o, (size_t)maxS * 4096, 2);
        alloc(&d_gate, (size_t)maxS * 4096, 2);
        alloc(&d_qkv, (size_t)maxS * 8192, 2);
        alloc(&d_convout, (size_t)maxS * 8192, 2);
        alloc(&d_z, (size_t)maxS * 4096, 2);
        alloc(&d_b, (size_t)maxS * 32, 2);
        alloc(&d_a, (size_t)maxS * 32, 2);
        alloc(&d_lr, (size_t)maxS * cfg.hc_low, 2);
        alloc(&d_ple_emb, (size_t)maxS * H, 2);
        alloc(&d_pk, (size_t)maxS * HX, 2);
        alloc(&d_pq, (size_t)maxS * HX, 2);
        alloc(&d_gv, (size_t)maxS * HX, 2);
        alloc(&d_normconv, (size_t)maxS * HX, 2);
        alloc(&d_sg, (size_t)maxS * 512, 2);
        alloc(&d_su, (size_t)maxS * 512, 2);
        alloc(&d_sh, (size_t)maxS * H, 2);
        alloc(&d_moe, (size_t)maxS * H, 2);
        alloc(&d_final, (size_t)maxS * H, 2);
        alloc(&d_exp_gate, 512, 2);
        alloc(&d_exp_up, 512, 2);
        alloc(&d_exp_h, 512, 2);
        alloc(&d_exp_y, 2048, 2);
        alloc(&d_router, (size_t)maxS * 256, 4);
        alloc(&d_grp_idx, (size_t)256 * maxS, 4);
        alloc(&d_grp_w, (size_t)256 * maxS, 4);
        alloc(&d_mt_a, (size_t)maxS * 512, 2);
        alloc(&d_mt_b, (size_t)maxS * 512, 2);
        alloc(&d_mt_y, (size_t)maxS * 2048, 2);
        alloc(&d_mt_x, (size_t)maxS * cfg.hidden, 2);
        CU_CHECK(cudaMalloc((void**)&d_dqA, (size_t)2048 * 2048 * 2));
        CU_CHECK(cudaMalloc((void**)&d_dqB, (size_t)2048 * 2048 * 2));
        alloc(&d_sgate, (size_t)maxS, 4);
        alloc(&d_inj, (size_t)maxS * HC, 4);
        alloc(&d_gdn_g, (size_t)maxS * 32, 4);
        alloc(&d_gdn_beta, (size_t)maxS * 32, 4);
        d_scores = nullptr;
        d_p = nullptr;
        alloc(&d_logits, cfg.vocab, 4);
        alloc(&d_targets, maxS, 4);
        alloc(&d_nll, maxS, 4);
        if (opts.expert_source == "nvfp4") {
            const size_t rows = (size_t)maxS * 8 + 128;  // topk <= 8 + one padded 128-row tile
            alloc(&d_x4, (size_t)maxS * (H / 2), 1);
            alloc(&d_xs, (size_t)maxS * (H / 16), 1);
            alloc(&d_amax, 4, 4);
            alloc(&d_bgu, rows * 512, 2);
            alloc(&d_bup, rows * 512, 2);
            alloc(&d_bdwn, rows * H, 2);
            alloc(&d_bh4, rows * 256, 1);
            alloc(&d_bhs, rows * 32, 1);
            alloc(&d_cnt, 256, 4);
            alloc(&d_base, 256, 4);
            alloc(&d_roff, (size_t)maxS * 8, 4);
            alloc(&d_rw, (size_t)maxS * 8, 4);
            alloc(&d_pwg, 256, sizeof(void*));
            alloc(&d_psg, 256, sizeof(void*));
            alloc(&d_pwu, 256, sizeof(void*));
            alloc(&d_psu, 256, sizeof(void*));
            alloc(&d_pwd, 256, sizeof(void*));
            alloc(&d_psd, 256, sizeof(void*));
            alloc(&d_pgg, 256, sizeof(void*));
            alloc(&d_pgu, 256, sizeof(void*));
            alloc(&d_pgd, 256, sizeof(void*));
        }
        int n_full = 0;
        for (int i = 0; i < cfg.layers; ++i) n_full += cfg.full[i] ? 1 : 0;
        kv_.resize(n_full);
        int n_gdn = cfg.layers - n_full;
        alloc(&d_gdn_state, (size_t)n_gdn * 32 * 128 * 128, 4);
        alloc(&d_conv_state, (size_t)n_gdn * 8192 * 3, 4);
        alloc(&d_ple_conv_state, (size_t)8192 * 9, 4);
        host_router.resize((size_t)maxS * 256);
        host_ple.resize((size_t)maxS * H);
    }

    void reset_state() {
        pos = 0;
        eos_pos = -1;
        hist[0] = hist[1] = kEosTokenId;
        int n_gdn = 0;
        for (int i = 0; i < cfg.layers; ++i) n_gdn += cfg.full[i] ? 0 : 1;
        CU_CHECK(cudaMemsetAsync(d_gdn_state, 0, (size_t)n_gdn * 32 * 128 * 128 * 4, stream));
        CU_CHECK(cudaMemsetAsync(d_conv_state, 0, (size_t)n_gdn * 8192 * 3 * 4, stream));
        CU_CHECK(cudaMemsetAsync(d_ple_conv_state, 0, (size_t)8192 * 9 * 4, stream));
        CU_CHECK(cudaStreamSynchronize(stream));
    }

    std::shared_ptr<ContextSnapshot> save_snapshot_impl() {
        CU_CHECK(cudaStreamSynchronize(stream));
        auto snap = std::make_shared<ContextSnapshot>();
        snap->pos = pos;
        snap->rope_next = rope_next;
        snap->eos_pos = eos_pos;
        snap->hist[0] = hist[0];
        snap->hist[1] = hist[1];
        const size_t per = (size_t)cfg.kv_heads * cfg.head_dim;
        snap->kv_k.resize(kv_.size());
        snap->kv_v.resize(kv_.size());
        size_t total = 0;
        for (size_t i = 0; i < kv_.size(); ++i) {
            size_t bytes = (size_t)pos * per * sizeof(bf16);
            if (!bytes) continue;
            void* pk = nullptr;
            void* pv = nullptr;
            CU_CHECK(cudaMallocHost(&pk, bytes));
            CU_CHECK(cudaMallocHost(&pv, bytes));
            CU_CHECK(cudaMemcpy(pk, kv_[i].k, bytes, cudaMemcpyDeviceToHost));
            CU_CHECK(cudaMemcpy(pv, kv_[i].v, bytes, cudaMemcpyDeviceToHost));
            snap->kv_k[i] = {pk, bytes};
            snap->kv_v[i] = {pv, bytes};
            total += 2 * bytes;
        }
        int n_gdn = 0;
        for (int i = 0; i < cfg.layers; ++i) n_gdn += cfg.full[i] ? 0 : 1;
        size_t gdn_bytes = (size_t)n_gdn * 32 * 128 * 128 * 4;
        size_t conv_bytes = (size_t)n_gdn * 8192 * 3 * 4;
        size_t ple_bytes = (size_t)8192 * 9 * 4;
        CU_CHECK(cudaMallocHost(&snap->gdn.p, gdn_bytes));
        CU_CHECK(cudaMallocHost(&snap->conv.p, conv_bytes));
        CU_CHECK(cudaMallocHost(&snap->ple_conv.p, ple_bytes));
        snap->gdn.bytes = gdn_bytes;
        snap->conv.bytes = conv_bytes;
        snap->ple_conv.bytes = ple_bytes;
        CU_CHECK(cudaMemcpy(snap->gdn.p, d_gdn_state, gdn_bytes, cudaMemcpyDeviceToHost));
        CU_CHECK(cudaMemcpy(snap->conv.p, d_conv_state, conv_bytes, cudaMemcpyDeviceToHost));
        CU_CHECK(cudaMemcpy(snap->ple_conv.p, d_ple_conv_state, ple_bytes, cudaMemcpyDeviceToHost));
        snap->logits = last_logits;
        snap->total = total + gdn_bytes + conv_bytes + ple_bytes +
                      snap->logits.size() * sizeof(float);
        return snap;
    }

    void load_snapshot_impl(const std::shared_ptr<ContextSnapshot>& s) {
        if (!s) throw std::runtime_error("null context snapshot");
        const size_t per = (size_t)cfg.kv_heads * cfg.head_dim;
        pos = s->pos;
        rope_next = s->rope_next;
        eos_pos = s->eos_pos;
        hist[0] = s->hist[0];
        hist[1] = s->hist[1];
        img_feat_off = 0;
        for (size_t i = 0; i < kv_.size(); ++i) {
            ensure_kv((int)i, s->pos);
            if (s->pos > 0 && i < s->kv_k.size() && s->kv_k[i].p) {
                size_t bytes = (size_t)s->pos * per * sizeof(bf16);
                CU_CHECK(cudaMemcpyAsync(kv_[i].k, s->kv_k[i].p, bytes, cudaMemcpyHostToDevice,
                                         stream));
                CU_CHECK(cudaMemcpyAsync(kv_[i].v, s->kv_v[i].p, bytes, cudaMemcpyHostToDevice,
                                         stream));
            }
        }
        CU_CHECK(cudaMemcpyAsync(d_gdn_state, s->gdn.p, s->gdn.bytes, cudaMemcpyHostToDevice,
                                 stream));
        CU_CHECK(cudaMemcpyAsync(d_conv_state, s->conv.p, s->conv.bytes, cudaMemcpyHostToDevice,
                                 stream));
        CU_CHECK(cudaMemcpyAsync(d_ple_conv_state, s->ple_conv.p, s->ple_conv.bytes,
                                 cudaMemcpyHostToDevice, stream));
        last_logits = s->logits;
    }

    void prefill_prompt(const std::vector<int32_t>& ids, bool reset);
    void score_final_rows(int S, const int32_t* host_targets, float* host_nll);
    std::vector<float> score_prompt(const std::vector<int32_t>& ids,
                                    const std::vector<int32_t>& next_ids, bool reset);

    // ---- helpers ----
    void hyper_prepare(const HyperW& w, int S) {
        const int HX = cfg.hidden * cfg.hc;
        CU_CHECK(cudaMemcpyAsync(d_hyper, d_h, (size_t)S * HX * 2, cudaMemcpyDeviceToDevice, stream));
        k_rmsnorm<<<S, 256, 0, stream>>>(d_hn, d_h, w.norm, HX, cfg.hidden, cfg.eps);
        mm_w(S, cfg.hc_low, HX, d_hn, HX, w.down, d_lr, cfg.hc_low, false);
        int n = S * cfg.hc_low;
        k_scale_silu<<<(n + 255) / 256, 256, 0, stream>>>(d_lr, n, 1.f / cfg.hc);
        mm_w(S, HX, cfg.hc_low, d_lr, cfg.hc_low, w.up, d_mix, HX, false);
        k_sigmoid_inplace<<<(S * HX + 255) / 256, 256, 0, stream>>>(d_mix, S * HX);
        if (!dump_dir.empty() && dbg_layer == 0 && dbg_block == 1) {
            write_f32("L0_hyper_copy", d_hyper, (size_t)S * HX);
            write_f32("L0_normw", w.norm, (size_t)HX);
            write_f32("L0_hn", d_hn, (size_t)S * HX);
            write_f32("L0_lr", d_lr, (size_t)S * cfg.hc_low);
            write_f32("L0_mixup", d_mix, (size_t)S * HX);
        }
        k_hyper_mix<<<S, 256, 0, stream>>>(d_mixed, d_hn, d_mix, cfg.hidden, cfg.hc);
    }

    void hyper_inject(const HyperW& w, int S, const bf16* block) {
        mm_w(S, 4, cfg.hidden * cfg.hc, d_hn, cfg.hidden * cfg.hc, w.inject, d_inj, 4, true);
        k_inject_act<<<(S * 4 + 255) / 256, 256, 0, stream>>>(d_inj, S * 4, (float)cfg.hc);
        dim3 grid((cfg.hidden * cfg.hc + 255) / 256, S);
        k_hyper_inject<<<grid, 256, 0, stream>>>(d_h, d_hyper, block, d_inj, cfg.hidden, cfg.hc);
    }

    void vision_ensure(int P) {
        if ((size_t)P <= vcapP) return;
        size_t cap = vcapP ? vcapP : 512;
        while (cap < (size_t)P) cap *= 2;
        auto ral = [&](auto** pp, size_t n, size_t esz) {
            if (*pp) CU_CHECK(cudaFree(*pp));
            CU_CHECK(cudaMalloc((void**)pp, n * esz));
        };
        ral(&d_vpat, cap * 1536, 2);
        ral(&d_vx, cap * kVisionDim, 2);
        ral(&d_vb1, cap * kVisionDim, 2);
        ral(&d_vb2, cap * kVisionDim, 2);
        ral(&d_vqg, cap * 3 * kVisionDim, 2);
        ral(&d_vq, cap * kVisionDim, 2);
        ral(&d_vk, cap * kVisionDim, 2);
        ral(&d_vv, cap * kVisionDim, 2);
        ral(&d_vo, cap * kVisionDim, 2);
        ral(&d_vmlp, cap * kVisionInter, 2);
        ral(&d_vof32, cap * kVisionDim, 4);
        ral(&d_vidx, cap * 4, 4);
        ral(&d_vwgt, cap * 4, 4);
        ral(&d_vh, cap, 4);
        ral(&d_vw, cap, 4);
        vcapP = cap;
    }

    void load_vision() {
        if (vw.loaded) return;
        const std::string p = "model.visual.";
        size_t total = 0;
        vw.pw = load_bf16(p + "patch_embed.proj.weight", &total);
        vw.pb = load_bf16(p + "patch_embed.proj.bias", &total);
        vw.posemb = load_bf16(p + "pos_embed.weight", &total);
        vw.blocks.resize(kVisionDepth);
        for (int i = 0; i < kVisionDepth; ++i) {
            auto& b = vw.blocks[i];
            const std::string q = p + "blocks." + std::to_string(i) + ".";
            b.ln1w = load_bf16(q + "norm1.weight", &total);
            b.ln1b = load_bf16(q + "norm1.bias", &total);
            b.ln2w = load_bf16(q + "norm2.weight", &total);
            b.ln2b = load_bf16(q + "norm2.bias", &total);
            b.qkvw = load_bf16(q + "attn.qkv.weight", &total);
            b.qkvb = load_bf16(q + "attn.qkv.bias", &total);
            b.pow_ = load_bf16(q + "attn.proj.weight", &total);
            b.pob = load_bf16(q + "attn.proj.bias", &total);
            b.fc1w = load_bf16(q + "mlp.linear_fc1.weight", &total);
            b.fc1b = load_bf16(q + "mlp.linear_fc1.bias", &total);
            b.fc2w = load_bf16(q + "mlp.linear_fc2.weight", &total);
            b.fc2b = load_bf16(q + "mlp.linear_fc2.bias", &total);
        }
        vw.mlnw = load_bf16(p + "merger.norm.weight", &total);
        vw.mlnb = load_bf16(p + "merger.norm.bias", &total);
        vw.mfc1w = load_bf16(p + "merger.linear_fc1.weight", &total);
        vw.mfc1b = load_bf16(p + "merger.linear_fc1.bias", &total);
        vw.mfc2w = load_bf16(p + "merger.linear_fc2.weight", &total);
        vw.mfc2b = load_bf16(p + "merger.linear_fc2.bias", &total);
        vw.loaded = true;
        if (opts.verbose)
            std::fprintf(stderr, "[engine] vision weights loaded: %.3f GB\n", total / 1e9);
    }

    // M=1 fast path: custom BF16 GEMV instead of cuBLAS GEMM.
    void mm(int M, int N, int K, const bf16* A, int lda, const bf16* B, int ldb, void* C, int ldc,
            bool f32out) {
        if (M == 1 && !no_gemv) {
            int blocks = (N * 32 + 255) / 256;
            if (f32out)
                k_bf16_gemv_f32<<<blocks, 256, 0, stream>>>(static_cast<float*>(C), A, B, N, K);
            else
                k_bf16_gemv_bf16<<<blocks, 256, 0, stream>>>(static_cast<bf16*>(C), A, B, N, K);
            return;
        }
        mm_nt(cublas, M, N, K, A, lda, B, ldb, C, ldc, f32out);
    }

    void ensure_dqw(size_t n) {
        if (n <= dqw_cap) return;
        size_t cap = dqw_cap ? dqw_cap * 2 : (1u << 24);
        while (cap < n) cap *= 2;
        if (d_dqw) CU_CHECK(cudaFree(d_dqw));
        CU_CHECK(cudaMalloc((void**)&d_dqw, cap * 2));
        dqw_cap = cap;
    }

    // INT8 (per-row) weight matmul: GEMV at M=1 (decode); dequant-to-BF16 + tensor-core
    // GEMM for prefill. Core weights stay INT8 in VRAM.
    void mm_w(int M, int N, int K, const bf16* A, int lda, const Q8W& W, void* C, int ldc,
              bool f32out) {
        if (M == 1) {
            // Decode: native INT8 GEMV, weights stay quantized (no materialized dequant).
            int blocks = (N * 32 + 255) / 256;
            if (f32out)
                k_int8_gemv_f32<<<blocks, 256, 0, stream>>>(static_cast<float*>(C), A, W.q, W.s, N,
                                                            K);
            else
                k_int8_gemv_bf16<<<blocks, 256, 0, stream>>>(static_cast<bf16*>(C), A, W.q, W.s, N,
                                                             K);
            return;
        }
        // Prefill: native INT8 tensor-core GEMM (W8A8) with per-row scale epilogue.
        // Falls back to dequant+BF16 GEMM for shapes INT8 GEMM cannot take.
        if (int8_gemm_ok && lda == K && (M % 4) == 0 && (N % 4) == 0 && (K % 4) == 0) {
            ensure_i8_gemm((size_t)M * K, (size_t)M * N, M);
            k_quant_act_i8_row<<<M, 256, 0, stream>>>(d_qa, d_sa, A, K);
            int32_t one = 1, zero = 0;
            cublasStatus_t st = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W.q, CUDA_R_8I, K, d_qa,
                CUDA_R_8I, K, &zero, d_c32, CUDA_R_32I, N, CUBLAS_COMPUTE_32I,
                CUBLAS_GEMM_DEFAULT);
            if (st == CUBLAS_STATUS_SUCCESS) {
                k_scale_i8_out<<<(unsigned)(((size_t)M * N + 255) / 256), 256, 0, stream>>>(
                    C, d_c32, d_sa, W.s, M, N, f32out);
                return;
            }
            int8_gemm_ok = false;
        }
        ensure_dqw((size_t)N * K);
        size_t total = (size_t)N * K;
        k_dequant_i8<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(d_dqw, W.q, W.s, N, K, K);
        mm_nt(cublas, M, N, K, A, lda, d_dqw, K, C, ldc, f32out);
    }

    void ensure_i8_gemm(size_t qa_n, size_t c_n, int rows) {
        if (qa_n > qa_cap) {
            if (d_qa) CU_CHECK(cudaFree(d_qa));
            if (d_sa) CU_CHECK(cudaFree(d_sa));
            size_t cap = qa_cap ? qa_cap * 2 : (1u << 24);
            while (cap < qa_n) cap *= 2;
            CU_CHECK(cudaMalloc((void**)&d_qa, cap));
            CU_CHECK(cudaMalloc((void**)&d_sa, (size_t)maxS * 4));
            qa_cap = cap;
        }
        if (c_n > c32_cap) {
            if (d_c32) CU_CHECK(cudaFree(d_c32));
            size_t cap = c32_cap ? c32_cap * 2 : (1u << 22);
            while (cap < c_n) cap *= 2;
            CU_CHECK(cudaMalloc((void**)&d_c32, cap * 4));
            c32_cap = cap;
        }
        (void)rows;
    }

    void gdn_layer(int li, LayerW& L, int S) {
        const int H = cfg.hidden;
        int gidx = 0;
        for (int i = 0; i < li; ++i) gidx += cfg.full[i] ? 0 : 1;
        mm_w(S, 8192, H, d_mixed, H, L.g.qkv, d_qg, 8192, false);
        mm_w(S, 4096, H, d_mixed, H, L.g.z, d_z, 4096, false);
        mm_w(S, 32, H, d_mixed, H, L.g.b, d_b, 32, false);
        mm_w(S, 32, H, d_mixed, H, L.g.a, d_a, 32, false);
        k_conv1d_silu<<<(8192 + 255) / 256, 256, 0, stream>>>(d_qkv, d_qg, L.g.conv,
                                                             d_conv_state + (size_t)gidx * 8192 * 3, S,
                                                             8192, 4, 1);
        k_gdn_gb<<<(S * 32 + 255) / 256, 256, 0, stream>>>(d_gdn_g, d_gdn_beta, d_a, d_b, L.g.alog,
                                                           L.g.dt, S * 32);
        size_t smem = 128 * 128 * 4 + 3 * 128 * 4 + 64 * 4;
        k_gdn_recurrent<<<32, 128, smem, stream>>>(d_o, d_qkv, d_gdn_g, d_gdn_beta,
                                                   d_gdn_state + (size_t)gidx * 32 * 128 * 128, S);
        CU_CHECK(cudaGetLastError());
        k_rmsnorm_gated<<<S * 32, 128, 0, stream>>>(d_o, d_o, d_z, L.g.norm, 128, cfg.eps);
        mm_w(S, H, 4096, d_o, 4096, L.g.out, d_block, H, false);
    }

    void ensure_scores(size_t n) {
        if (n <= scores_cap) return;
        size_t cap = scores_cap ? scores_cap * 2 : (1u << 20);
        while (cap < n) cap *= 2;
        if (d_scores) CU_CHECK(cudaFree(d_scores));
        if (d_p) CU_CHECK(cudaFree(d_p));
        CU_CHECK(cudaMalloc((void**)&d_scores, cap * 4));
        CU_CHECK(cudaMalloc((void**)&d_p, cap * 2));
        scores_cap = cap;
        p_cap = cap;
    }

    void ensure_kv(int idx, int need_tokens) {
        GrowKv& g = kv_[idx];
        if ((size_t)need_tokens <= g.cap) return;
        size_t ncap = g.cap ? g.cap * 2 : 512;
        while (ncap < (size_t)need_tokens) ncap *= 2;
        if (ncap > (size_t)opts.max_ctx) ncap = (size_t)opts.max_ctx;
        size_t per = (size_t)cfg.kv_heads * cfg.head_dim;
        bf16* nk = nullptr;
        bf16* nv = nullptr;
        CU_CHECK(cudaMalloc(&nk, ncap * per * 2));
        CU_CHECK(cudaMalloc(&nv, ncap * per * 2));
        if (g.k) {
            CU_CHECK(cudaMemcpyAsync(nk, g.k, g.cap * per * 2, cudaMemcpyDeviceToDevice, stream));
            CU_CHECK(cudaMemcpyAsync(nv, g.v, g.cap * per * 2, cudaMemcpyDeviceToDevice, stream));
            CU_CHECK(cudaStreamSynchronize(stream));
            CU_CHECK(cudaFree(g.k));
            CU_CHECK(cudaFree(g.v));
        }
        g.k = nk;
        g.v = nv;
        g.cap = ncap;
    }

    void attn_layer(int li, LayerW& L, int S, int pos0, bool prefill) {
        const int H = cfg.hidden, HD = cfg.head_dim, NH = cfg.heads, NK = cfg.kv_heads;
        int fidx = 0;
        for (int i = 0; i < li; ++i) fidx += cfg.full[i] ? 1 : 0;
        mm_w(S, NH * HD * 2, H, d_mixed, H, L.a.q, d_qg, NH * HD * 2, false);
        k_split_qgate<<<dim3(NH, S), 256, 0, stream>>>(d_q, d_gate, d_qg, S);
        mm_w(S, NK * HD, H, d_mixed, H, L.a.k, d_k, NK * HD, false);
        mm_w(S, NK * HD, H, d_mixed, H, L.a.v, d_v, NK * HD, false);
        // q/k norms (per head, RMSNorm with 1+w)
        k_rmsnorm<<<S * NH, 256, 0, stream>>>(d_q, d_q, L.a.qn, HD, HD, cfg.eps);
        k_rmsnorm<<<S * NK, 256, 0, stream>>>(d_k, d_k, L.a.kn, HD, HD, cfg.eps);
        k_rope_mrope<<<S * (NH + NK), 32, 0, stream>>>(
            d_q, d_k, S, NH, NK, HD, cfg.rope_dim, cfg.theta, pos_ptr, pos_scalar);
        ensure_kv(fidx, pos0 + S);
        k_kv_write<<<dim3(NK, S), 256, 0, stream>>>(kv_[fidx].k, kv_[fidx].v, d_k, d_v, NK, pos0, HD);
        if (prefill && S > 1) {
            int npos = pos0 + S;
            ensure_scores((size_t)S * npos);
            for (int h = 0; h < NH; ++h) {
                int kv = h / (NH / NK);
                mm(S, npos, HD, d_q + h * HD, NH * HD, kv_[fidx].k + kv * HD, NK * HD,
                   d_scores, npos, true);
                k_softmax_causal<<<S, 256, 0, stream>>>(d_scores, d_p, npos, pos0,
                                                        1.0f / sqrtf((float)HD));
                mm_nn(cublas, S, HD, npos, d_p, npos, kv_[fidx].v + kv * HD, NK * HD, d_o + h * HD,
                      NH * HD);
            }
        } else {
            const int chunk = 4096;
            size_t smem = (size_t)chunk * 4 + 64 * 4;
            k_attn_decode<<<NH, 256, smem, stream>>>(d_o, d_q, kv_[fidx].k, kv_[fidx].v, pos0 + S, NH,
                                                     NK, HD, 1.0f / sqrtf((float)HD), chunk);
        }
        k_mul_sigmoid<<<(S * 4096 + 255) / 256, 256, 0, stream>>>(d_o, d_gate, S * 4096);
        mm_w(S, H, 4096, d_o, 4096, L.a.o, d_block, H, false);
    }

    // Copy the 3 expert tensors (weights then scales) into a pinned staging slot.
    // Uses bulk pread (sequential readahead) instead of page-faulting the mmap.
    void stage_expert_to(int li, int e, uint8_t* dst) {
        const std::string p = "model.language_model.layers." + std::to_string(li) +
                              ".mlp.experts." + std::to_string(e) + ".";
        const char* projs[3] = {"gate_proj", "up_proj", "down_proj"};
        uint8_t* sbase = dst + ExpertCache::kProjBytes * 3;
        for (int i = 0; i < 3; ++i) {
            const auto& ti = store.info(p + projs[i] + ".weight");
            const auto& ts = store.info(p + projs[i] + ".weight_scale_inv");
            if (!store.files()[ti.shard]->pread_bulk(ti.file_offset,
                                                    dst + (size_t)i * ExpertCache::kProjBytes,
                                                    ExpertCache::kProjBytes))
                throw std::runtime_error("pread expert weight failed: " + ti.name);
            if (!store.files()[ts.shard]->pread_bulk(ts.file_offset, sbase + (size_t)i * 256,
                                                    ts.nbytes))
                throw std::runtime_error("pread expert scale failed: " + ts.name);
        }
    }

    void moe_layer(int li, LayerW& L, int S) {
        const int H = cfg.hidden;
        mm_w(S, 256, H, d_mixed, H, L.m.r, d_router, 256, true);
        CU_CHECK(cudaMemcpyAsync(host_router.data(), d_router, (size_t)S * 256 * 4,
                                 cudaMemcpyDeviceToHost, stream));
        CU_CHECK(cudaStreamSynchronize(stream));
        if (!dump_dir.empty() && li == 0) {
            char path[1024];
            std::snprintf(path, sizeof(path), "%s/L0_router.f32", dump_dir.c_str());
            FILE* f = std::fopen(path, "wb");
            if (f) { std::fwrite(host_router.data(), 4, (size_t)S * 256, f); std::fclose(f); }
        }
        // Top-k selection on host (256 logits/token), renormalized like the reference.
        struct Sel { int t, e; float w; };
        std::vector<Sel> sels;
        sels.reserve((size_t)S * cfg.top_k);
        for (int t = 0; t < S; ++t) {
            const float* r = host_router.data() + (size_t)t * 256;
            float mx = -INFINITY;
            for (int i = 0; i < 256; ++i) mx = std::max(mx, r[i]);
            float p[256], sum = 0.f;
            for (int i = 0; i < 256; ++i) { p[i] = std::exp(r[i] - mx); sum += p[i]; }
            int idx[8];
            float wts[8], wsum = 0.f;
            for (int j = 0; j < cfg.top_k; ++j) {
                int bi = -1;
                float best = -1.f;
                for (int i = 0; i < 256; ++i) {
                    bool used = false;
                    for (int q = 0; q < j; ++q)
                        if (idx[q] == i) used = true;
                    if (used) continue;
                    float pv = p[i] / sum;
                    if (pv > best) { best = pv; bi = i; }
                }
                idx[j] = bi;
                wts[j] = best;
                wsum += best;
            }
            for (int j = 0; j < cfg.top_k; ++j) sels.push_back({t, idx[j], wts[j] / wsum});
        }
        // Shared expert on GPU (overlaps with the CPU staging below).
        mm_w(S, 512, H, d_mixed, H, L.m.sg, d_sg, 512, false);
        mm_w(S, 512, H, d_mixed, H, L.m.su, d_su, 512, false);
        k_swiglu<<<(S * 512 + 255) / 256, 256, 0, stream>>>(d_sg, d_sg, d_su, S * 512);
        mm_w(S, H, 512, d_sg, 512, L.m.sd, d_moe, H, false);
        mm_w(S, 1, H, d_mixed, H, L.m.sgate, d_sgate, 1, true);
        {
            dim3 grid((H + 255) / 256, S);
            k_scale_rows_sigmoid<<<grid, 256, 0, stream>>>(d_moe, d_sgate, S, H);
        }
        if (!dump_dir.empty() && li == 0) write_f32("L0_moe_shared", d_moe, (size_t)S * H);
        // Resolve unique experts for this layer; stage misses in parallel (OpenMP).
        std::unordered_map<int, int> slot_of;
        std::vector<std::pair<int, int>> fills;
        for (auto& s : sels) {
            if (slot_of.count(s.e)) continue;
            ++stat_lookup;
            int key = li * 256 + s.e;
            int slot = exp_cache.find(key);
            if (slot < 0) {
                ++stat_miss;
                slot = exp_cache.allocate(key);
                fills.push_back({s.e, slot});
            }
            slot_of[s.e] = slot;
        }
        if (!fills.empty()) {
            auto c0 = std::chrono::steady_clock::now();
            const size_t stride = ExpertCache::kProjBytes * 3 + 4096;
            std::atomic<int> failed{0};
            if (use_int4 || use_fp8 || use_nvfp4) {
#pragma omp parallel for num_threads(4) schedule(dynamic, 1)
                for (int i = 0; i < (int)fills.size(); ++i) {
                    if (failed.load(std::memory_order_relaxed)) continue;
                    int tid = omp_get_thread_num() % 4;
                    uint8_t* buf = h_stage + stride * tid;
                    uint64_t gi = (uint64_t)(li * 256 + fills[i].first);
                    if (!int4_file->pread_bulk(gi * (uint64_t)int4_stride, buf, (size_t)int4_stride)) {
                        failed.store(1);
                        continue;
                    }
                    cudaMemcpy(exp_cache.wptr(fills[i].second, 0), buf, (size_t)int4_stride,
                               cudaMemcpyHostToDevice);
                }
            } else {
#pragma omp parallel for num_threads(4) schedule(dynamic, 1)
                for (int i = 0; i < (int)fills.size(); ++i) {
                    if (failed.load(std::memory_order_relaxed)) continue;
                    try {
                        int tid = omp_get_thread_num() % 4;
                        uint8_t* buf = h_stage + stride * tid;
                        stage_expert_to(li, fills[i].first, buf);
                        int slot = fills[i].second;
                        cudaMemcpy(exp_cache.wptr(slot, 0), buf, ExpertCache::kProjBytes * 3,
                                   cudaMemcpyHostToDevice);
                        cudaMemcpy(exp_cache.sptr(slot, 0), buf + ExpertCache::kProjBytes * 3,
                                   3 * 64 * 4, cudaMemcpyHostToDevice);
                    } catch (...) {
                        failed.store(1);
                    }
                }
            }
            if (failed.load()) throw std::runtime_error("expert staging failed (disk read error)");
            t_stage_cpu +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count() * 1e3;
        }
        if (!dump_dir.empty() && li == 0) {
            CU_CHECK(cudaStreamSynchronize(stream));
            int slot = slot_of[sels[0].e];
            std::vector<uint8_t> sb(4096);
            CU_CHECK(cudaMemcpy(sb.data(), exp_cache.wptr(slot, 0), 4096, cudaMemcpyDeviceToHost));
            char path[1024];
            std::snprintf(path, sizeof(path), "%s/slot_gate.bin", dump_dir.c_str());
            FILE* f = std::fopen(path, "wb");
            std::fwrite(sb.data(), 1, 4096, f);
            std::fclose(f);
            // Original per-expert FP8 tensors are not present in the Q4E pack; skip if absent.
            try {
                const std::string gp = "model.language_model.layers.0.mlp.experts." +
                                       std::to_string(sels[0].e) + ".gate_proj.weight";
                std::memcpy(sb.data(), store.data(gp), 4096);
                std::snprintf(path, sizeof(path), "%s/file_gate.bin", dump_dir.c_str());
                f = std::fopen(path, "wb");
                std::fwrite(sb.data(), 1, 4096, f);
                std::fclose(f);
            } catch (...) {
            }
        }
        // Expert FFNs.
        if (S == 1) {
            int ne = (int)sels.size();
            if (use_nvfp4) {
                Fp4Ptrs ga{}, gb{}, gd{};
                for (int j = 0; j < ne; ++j) {
                    int slot = slot_of[sels[j].e];
                    ga.w[j] = exp_cache.wptr(slot, 0);
                    ga.s[j] = exp_cache.sbptr(slot, 0);
                    ga.g[j] = exp_cache.gptr(slot, 0);
                    gb.w[j] = exp_cache.wptr(slot, 1);
                    gb.s[j] = exp_cache.sbptr(slot, 1);
                    gb.g[j] = exp_cache.gptr(slot, 1);
                    gd.w[j] = exp_cache.wptr(slot, 2);
                    gd.s[j] = exp_cache.sbptr(slot, 2);
                    gd.g[j] = exp_cache.gptr(slot, 2);
                }
                dim3 g2((512 * 32 + 255) / 256, ne);
                k_nvfp4_gemv2_grouped<<<g2, 256, 0, stream>>>(d_mt_a, d_mt_b, d_mixed, ga, gb, ne,
                                                              512, 2048);
                k_swiglu<<<(ne * 512 + 255) / 256, 256, 0, stream>>>(d_mt_a, d_mt_a, d_mt_b,
                                                                     ne * 512);
                dim3 g3((2048 * 32 + 255) / 256, ne);
                k_nvfp4_gemv_grouped<<<g3, 256, 0, stream>>>(d_mt_y, d_mt_a, gd, ne, 2048, 512,
                                                             512);
                float hw[8];
                for (int j = 0; j < ne; ++j) hw[j] = sels[j].w;
                CU_CHECK(cudaMemcpyAsync(d_grp_w, hw, (size_t)ne * 4, cudaMemcpyHostToDevice,
                                         stream));
                k_add_scaled_grouped<<<(H + 255) / 256, 256, 0, stream>>>(d_moe, d_mt_y, d_grp_w,
                                                                          ne, H);
            } else if (use_int4) {
                // One launch per projection for all top-k experts (instead of 4 launches each).
                Int4Ptrs ga{}, gb{}, gd{};
                for (int j = 0; j < ne; ++j) {
                    int slot = slot_of[sels[j].e];
                    ga.w[j] = exp_cache.wptr(slot, 0);
                    ga.s[j] = exp_cache.sptr(slot, 0);
                    gb.w[j] = exp_cache.wptr(slot, 1);
                    gb.s[j] = exp_cache.sptr(slot, 1);
                    gd.w[j] = exp_cache.wptr(slot, 2);
                    gd.s[j] = exp_cache.sptr(slot, 2);
                }
                dim3 g2((512 + 7) / 8, ne);
                k_int4_gemv2_grouped<<<g2, 256, 0, stream>>>(d_mt_a, d_mt_b, d_mixed, ga, gb, ne,
                                                             512, 2048, 512);
                k_swiglu<<<(ne * 512 + 255) / 256, 256, 0, stream>>>(d_mt_a, d_mt_a, d_mt_b,
                                                                     ne * 512);
                dim3 g3((2048 + 7) / 8, ne);
                k_int4_gemv_grouped<<<g3, 256, 0, stream>>>(d_mt_y, d_mt_a, gd, ne, 2048, 512, 512,
                                                            2048);
                float hw[8];
                for (int j = 0; j < ne; ++j) hw[j] = sels[j].w;
                CU_CHECK(cudaMemcpyAsync(d_grp_w, hw, (size_t)ne * 4, cudaMemcpyHostToDevice,
                                         stream));
                k_add_scaled_grouped<<<(H + 255) / 256, 256, 0, stream>>>(d_moe, d_mt_y, d_grp_w,
                                                                          ne, H);
            } else {
                for (auto& s : sels) {
                    int slot = slot_of[s.e];
                    const bf16* x = d_mixed + (size_t)s.t * H;
                    k_fp8_gemv<<<(512 + 7) / 8, 256, 0, stream>>>(
                        d_exp_gate, x, exp_cache.wptr(slot, 0), exp_cache.sptr(slot, 0), 512, 2048);
                    k_fp8_gemv<<<(512 + 7) / 8, 256, 0, stream>>>(
                        d_exp_up, x, exp_cache.wptr(slot, 1), exp_cache.sptr(slot, 1), 512, 2048);
                    k_swiglu<<<(512 + 255) / 256, 256, 0, stream>>>(d_exp_h, d_exp_gate, d_exp_up,
                                                                    512);
                    k_fp8_gemv<<<(2048 + 7) / 8, 256, 0, stream>>>(
                        d_exp_y, d_exp_h, exp_cache.wptr(slot, 2), exp_cache.sptr(slot, 2), 2048,
                        512);
                    k_add_scaled<<<(H + 255) / 256, 256, 0, stream>>>(
                        d_moe + (size_t)s.t * H, d_exp_y, s.w, H);
                }
            }
        } else {
            // Prefill: group tokens per expert so each expert's weights are read once.
            std::vector<std::vector<int>> tok_of(256);
            std::vector<std::vector<float>> w_of(256);
            for (auto& s : sels) {
                tok_of[s.e].push_back(s.t);
                w_of[s.e].push_back(s.w);
            }
            static thread_local std::vector<int32_t> h_idx;
            static thread_local std::vector<float> h_w;
            h_idx.assign((size_t)256 * maxS, 0);
            h_w.assign((size_t)256 * maxS, 0.f);
            for (int e = 0; e < 256; ++e) {
                for (size_t j = 0; j < tok_of[e].size(); ++j) {
                    h_idx[(size_t)e * maxS + j] = tok_of[e][j];
                    h_w[(size_t)e * maxS + j] = w_of[e][j];
                }
            }
            CU_CHECK(cudaMemcpyAsync(d_grp_idx, h_idx.data(), (size_t)256 * maxS * 4,
                                     cudaMemcpyHostToDevice, stream));
            CU_CHECK(cudaMemcpyAsync(d_grp_w, h_w.data(), (size_t)256 * maxS * 4,
                                     cudaMemcpyHostToDevice, stream));
            if (use_nvfp4 && nvfp4_mma) {
                // Quantize this layer's expert inputs once (per-tensor global scale).
                CU_CHECK(cudaMemsetAsync(d_amax, 0, 4, stream));
                k_amax_f32<<<64, 256, 0, stream>>>(d_amax, d_mixed, (size_t)S * H);
                k_fp4_inv_scale<<<1, 1, 0, stream>>>(d_amax);
                k_quant_fp4_rows<<<S, 256, 0, stream>>>(d_x4, d_xs, d_amax + 1, d_mixed, H);
            }
            for (int e = 0; e < 256; ++e) {
                int ne = (int)tok_of[e].size();
                if (!ne) continue;
                if (use_nvfp4 && nvfp4_mma) continue;  // batched launches below
                int slot = slot_of[e];
                const int32_t* idxe = d_grp_idx + (size_t)e * maxS;
                const float* we = d_grp_w + (size_t)e * maxS;
                if (use_nvfp4) {
                    // Same NVFP4 weights, dequantized: reference / fallback path.
                    dim3 gt((H + 255) / 256, ne);
                    k_gather_rows<<<gt, 256, 0, stream>>>(d_mt_x, d_mixed, idxe, ne, H);
                    const int DQT = 512 * 2048, DQD = 2048 * 512;
                    k_dequant_nvfp4<<<(DQT + 255) / 256, 256, 0, stream>>>(
                        d_dqA, exp_cache.wptr(slot, 0), exp_cache.sbptr(slot, 0),
                        exp_cache.gptr(slot, 0), 512, 2048);
                    k_dequant_nvfp4<<<(DQT + 255) / 256, 256, 0, stream>>>(
                        d_dqB, exp_cache.wptr(slot, 1), exp_cache.sbptr(slot, 1),
                        exp_cache.gptr(slot, 1), 512, 2048);
                    mm(ne, 512, H, d_mt_x, H, d_dqA, H, d_mt_a, 512, false);
                    mm(ne, 512, H, d_mt_x, H, d_dqB, H, d_mt_b, 512, false);
                    k_swiglu<<<(ne * 512 + 255) / 256, 256, 0, stream>>>(
                        d_mt_a, d_mt_a, d_mt_b, ne * 512);
                    k_dequant_nvfp4<<<(DQD + 255) / 256, 256, 0, stream>>>(
                        d_dqA, exp_cache.wptr(slot, 2), exp_cache.sbptr(slot, 2),
                        exp_cache.gptr(slot, 2), 2048, 512);
                    mm(ne, H, 512, d_mt_a, 512, d_dqA, 512, d_mt_y, H, false);
                } else if (use_int4 || use_fp8) {
                    // Prefill: dequantize this expert once (INT4 or FP8), then tensor-core GEMMs.
                    dim3 gt((H + 255) / 256, ne);
                    k_gather_rows<<<gt, 256, 0, stream>>>(d_mt_x, d_mixed, idxe, ne, H);
                    const int DQT = 512 * 2048;
                    const int DQD = 2048 * 512;
                    if (use_int4) {
                        k_dequant_int4<<<(DQT + 255) / 256, 256, 0, stream>>>(
                            d_dqA, exp_cache.wptr(slot, 0), exp_cache.sptr(slot, 0), 512, 2048);
                        k_dequant_int4<<<(DQT + 255) / 256, 256, 0, stream>>>(
                            d_dqB, exp_cache.wptr(slot, 1), exp_cache.sptr(slot, 1), 512, 2048);
                    } else {
                        k_dequant_fp8_block<<<(DQT + 255) / 256, 256, 0, stream>>>(
                            d_dqA, exp_cache.wptr(slot, 0), exp_cache.sptr(slot, 0), 512, 2048);
                        k_dequant_fp8_block<<<(DQT + 255) / 256, 256, 0, stream>>>(
                            d_dqB, exp_cache.wptr(slot, 1), exp_cache.sptr(slot, 1), 512, 2048);
                    }
                    mm(ne, 512, H, d_mt_x, H, d_dqA, H, d_mt_a, 512, false);
                    mm(ne, 512, H, d_mt_x, H, d_dqB, H, d_mt_b, 512, false);
                    k_swiglu<<<(ne * 512 + 255) / 256, 256, 0, stream>>>(d_mt_a, d_mt_a, d_mt_b,
                                                                         ne * 512);
                    if (use_int4)
                        k_dequant_int4<<<(DQD + 255) / 256, 256, 0, stream>>>(
                            d_dqA, exp_cache.wptr(slot, 2), exp_cache.sptr(slot, 2), 2048, 512);
                    else
                        k_dequant_fp8_block<<<(DQD + 255) / 256, 256, 0, stream>>>(
                            d_dqA, exp_cache.wptr(slot, 2), exp_cache.sptr(slot, 2), 2048, 512);
                    mm(ne, H, 512, d_mt_a, 512, d_dqA, 512, d_mt_y, H, false);
                } else {
                    dim3 g1((512 + 7) / 8, ne), g2((2048 + 7) / 8, ne);
                    k_fp8_gemv_mt<<<g1, 256, 0, stream>>>(d_mt_a, d_mixed, idxe,
                                                         exp_cache.wptr(slot, 0),
                                                         exp_cache.sptr(slot, 0), 512, 2048, ne);
                    k_fp8_gemv_mt<<<g1, 256, 0, stream>>>(d_mt_b, d_mixed, idxe,
                                                         exp_cache.wptr(slot, 1),
                                                         exp_cache.sptr(slot, 1), 512, 2048, ne);
                    k_swiglu<<<(ne * 512 + 255) / 256, 256, 0, stream>>>(d_mt_a, d_mt_a, d_mt_b,
                                                                         ne * 512);
                    k_fp8_gemv_mt<<<g2, 256, 0, stream>>>(d_mt_y, d_mt_a, nullptr,
                                                         exp_cache.wptr(slot, 2),
                                                         exp_cache.sptr(slot, 2), 2048, 512, ne);
                }
                dim3 gs((H + 255) / 256, ne);
                k_scatter_add_w<<<gs, 256, 0, stream>>>(d_moe, d_mt_y, idxe, we, ne, H);
            }
            if (use_nvfp4 && nvfp4_mma) {
                // Batched FP4 prefill: one launch each for gate+up, down, and the
                // deterministic routed-expert combine, over every active expert.
                const int topk = cfg.top_k;
                static thread_local std::vector<int32_t> h_cnt, h_base, h_roff;
                static thread_local std::vector<float> h_rw;
                static thread_local std::vector<uint8_t*> hwg(256), hsg(256), hwu(256),
                    hsu(256), hwd(256), hsd(256);
                static thread_local std::vector<float*> hgg(256), hgu(256), hgd(256);
                h_cnt.assign(256, 0);
                h_base.assign(256, 0);
                int total = 0;
                for (int e = 0; e < 256; ++e) {
                    h_cnt[e] = (int32_t)tok_of[e].size();
                    h_base[e] = total;
                    total += h_cnt[e];
                }
                h_roff.assign((size_t)S * topk, 0);
                h_rw.assign((size_t)S * topk, 0.f);
                std::vector<int> next_of(256, 0);
                for (size_t i = 0; i < sels.size(); ++i) {
                    const int t = sels[i].t, e = sels[i].e;
                    h_rw[i] = sels[i].w;
                    h_roff[i] = h_base[e] + next_of[e]++;
                }
                for (int e = 0; e < 256; ++e) {
                    auto it = slot_of.find(e);
                    hwg[e] = hsg[e] = hwu[e] = hsu[e] = hwd[e] = hsd[e] = nullptr;
                    hgg[e] = hgu[e] = hgd[e] = nullptr;
                    if (it == slot_of.end()) continue;
                    const int slot = it->second;
                    hwg[e] = exp_cache.wptr(slot, 0);
                    hsg[e] = exp_cache.sbptr(slot, 0);
                    hgg[e] = exp_cache.gptr(slot, 0);
                    hwu[e] = exp_cache.wptr(slot, 1);
                    hsu[e] = exp_cache.sbptr(slot, 1);
                    hgu[e] = exp_cache.gptr(slot, 1);
                    hwd[e] = exp_cache.wptr(slot, 2);
                    hsd[e] = exp_cache.sbptr(slot, 2);
                    hgd[e] = exp_cache.gptr(slot, 2);
                }
                auto up = [&](void* dst, const void* src, size_t bytes) {
                    CU_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
                };
                up(d_cnt, h_cnt.data(), 256 * 4);
                up(d_base, h_base.data(), 256 * 4);
                up(d_roff, h_roff.data(), (size_t)S * topk * 4);
                up(d_rw, h_rw.data(), (size_t)S * topk * 4);
                up(d_pwg, hwg.data(), 256 * sizeof(void*));
                up(d_psg, hsg.data(), 256 * sizeof(void*));
                up(d_pgg, hgg.data(), 256 * sizeof(void*));
                up(d_pwu, hwu.data(), 256 * sizeof(void*));
                up(d_psu, hsu.data(), 256 * sizeof(void*));
                up(d_pgu, hgu.data(), 256 * sizeof(void*));
                up(d_pwd, hwd.data(), 256 * sizeof(void*));
                up(d_psd, hsd.data(), 256 * sizeof(void*));
                up(d_pgd, hgd.data(), 256 * sizeof(void*));
                const size_t smem = (size_t)maxS * 4;
                k_nvfp4_moe_gu<<<dim3(16, 256), 256, smem, stream>>>(
                    d_bgu, d_bup, d_x4, d_xs, d_amax, d_grp_idx, maxS, d_cnt, d_base,
                    reinterpret_cast<const uint8_t* const*>(d_pwg),
                    reinterpret_cast<const uint8_t* const*>(d_psg),
                    reinterpret_cast<const float* const*>(d_pgg),
                    reinterpret_cast<const uint8_t* const*>(d_pwu),
                    reinterpret_cast<const uint8_t* const*>(d_psu),
                    reinterpret_cast<const float* const*>(d_pgu), H, 512);
                k_swiglu<<<(total * 512 + 255) / 256, 256, 0, stream>>>(d_bgu, d_bgu, d_bup,
                                                                         total * 512);
                CU_CHECK(cudaMemsetAsync(d_amax + 2, 0, 4, stream));
                k_amax_f32<<<64, 256, 0, stream>>>(d_amax + 2, d_bgu, (size_t)total * 512);
                k_fp4_inv_scale<<<1, 1, 0, stream>>>(d_amax + 2);
                k_quant_fp4_rows<<<total, 256, 0, stream>>>(d_bh4, d_bhs, d_amax + 3, d_bgu, 512);
                k_nvfp4_moe_down<<<dim3(H / 64, 256), 256, 0, stream>>>(
                    d_bdwn, d_bh4, d_bhs, d_amax + 2, d_cnt, d_base,
                    reinterpret_cast<const uint8_t* const*>(d_pwd),
                    reinterpret_cast<const uint8_t* const*>(d_psd),
                    reinterpret_cast<const float* const*>(d_pgd), H, 512, H);
                k_nvfp4_moe_combine<<<dim3((H + 255) / 256, S), 256, 0, stream>>>(
                    d_moe, d_bdwn, d_rw, d_roff, H, topk);
            }
        }
        if (!dump_dir.empty() && li == 0) write_f32("L0_moe_full", d_moe, (size_t)S * H);
    }

    void ple_layer(int li, int S, const std::vector<int32_t>& ids, int pos0) {
        const int H = cfg.hidden, HC = cfg.hc;
        // host ngram lookup + row gather
        std::vector<int64_t> vids(ids.begin(), ids.end());
        std::vector<int64_t> vh = {hist[0], hist[1]};
        // engine-level history handling for the first two positions only
        auto rows = nspec.lookup(vids, hist, pos0, eos_pos);
        std::atomic<int> ple_failed{0};
#pragma omp parallel for if (S >= 8) num_threads(4) schedule(dynamic, 32)
        for (int t = 0; t < S; ++t) {
            if (ple_failed.load(std::memory_order_relaxed)) continue;
            try {
                bf16* dst = host_ple.data() + (size_t)t * H;
                for (int h = 0; h < 16; ++h) {
                    auto addr = nspec.address(rows[t][h], store);
                    const auto& ti = store.info(nspec.shard_names[addr.shard]);
                    const uint8_t* p = store.data_at(ti, (uint64_t)addr.local_row * 128);
                    for (int d = 0; d < 128; ++d) {
                        float v = fp8_e4m3_to_f32(p[d]) * nspec.weight_scale;
                        uint16_t bits = f32_to_bf16_bits(v);
                        std::memcpy(&dst[h * 128 + d], &bits, 2);
                    }
                }
            } catch (...) {
                ple_failed.store(1);
            }
        }
        if (ple_failed.load()) throw std::runtime_error("PLE ngram gather failed");
        CU_CHECK(cudaMemcpyAsync(d_ple_emb, host_ple.data(), (size_t)S * H * 2, cudaMemcpyHostToDevice,
                                 stream));
        // key/value projections
        mm_w(S, 8192, H, d_ple_emb, H, ple.key, d_pk, 8192, false);
        // value into d_su temporarily? use d_b1 as value buffer [S][2048]
        mm_w(S, H, H, d_ple_emb, H, ple.val, d_b1, H, false);
        k_rmsnorm<<<S, 256, 0, stream>>>(d_pk, d_pk, ple.nk, 8192, H, cfg.eps);
        k_rmsnorm<<<S, 256, 0, stream>>>(d_pq, d_h, ple.nq, 8192, H, cfg.eps);
        k_ple_gate<<<dim3(HC, S), 256, 0, stream>>>(d_gv, d_pk, d_pq, d_b1, H, HC,
                                                    1.f / sqrtf((float)H));
        k_rmsnorm<<<S, 256, 0, stream>>>(d_normconv, d_gv, ple.nc, 8192, H, cfg.eps);
        k_conv1d_silu<<<(8192 + 255) / 256, 256, 0, stream>>>(d_convout, d_normconv, ple.conv,
                                                             d_ple_conv_state, S, 8192, 4, 3);
        k_add2<<<(S * 8192 + 255) / 256, 256, 0, stream>>>(d_h, d_gv, d_convout, S * 8192);
        (void)li;
    }

    void write_f32(const std::string& name, const bf16* d, size_t n) {
        CU_CHECK(cudaStreamSynchronize(stream));
        std::vector<bf16> buf(n);
        CU_CHECK(cudaMemcpy(buf.data(), d, n * 2, cudaMemcpyDeviceToHost));
        char path[1024];
        std::snprintf(path, sizeof(path), "%s\\%s.f32", dump_dir.c_str(), name.c_str());
        FILE* f = std::fopen(path, "wb");
        if (!f) throw std::runtime_error(std::string("cannot write ") + path);
        std::vector<float> tmp(n);
        for (size_t i = 0; i < n; ++i) {
            uint16_t bits;
            std::memcpy(&bits, &buf[i], 2);
            tmp[i] = bf16_bits_to_f32(bits);
        }
        std::fwrite(tmp.data(), 4, n, f);
        std::fclose(f);
    }

    int set_image(const std::string& path) {
        int w = 0, h = 0;
        std::vector<float> rgb;
        if (!read_image_rgb(path, w, h, rgb)) throw std::runtime_error("cannot load image: " + path);
        int hb = 0, wb = 0;
        smart_resize(h, w, hb, wb, opts.max_image_pixels);
        std::vector<float> img;
        resize_bilinear3(rgb, w, h, img, wb, hb);
        const int hp = hb / kVisionPatch, wp = wb / kVisionPatch;
        const int P = hp * wp;
        const int N = (hp / kVisionMerge) * (wp / kVisionMerge);
        vision_ensure(P);
        const int W2 = wp / 2;
        std::vector<uint16_t> pat((size_t)P * 1536);
        std::vector<int32_t> vidx((size_t)P * 4), vhh(P), vww(P);
        std::vector<float> vwgt((size_t)P * 4);
        const int side = kVisionPosGrid;
        for (int p = 0; p < P; ++p) {
            int b = p / 4;
            int dy = (p % 4) / 2, dx = (p % 4) % 2;
            int row = (b / W2) * 2 + dy, col = (b % W2) * 2 + dx;
            uint16_t* dst = pat.data() + (size_t)p * 1536;
            int o = 0;
            for (int c = 0; c < 3; ++c)
                for (int t = 0; t < 2; ++t)
                    for (int y = 0; y < 16; ++y)
                        for (int x = 0; x < 16; ++x) {
                            float v = img[(((size_t)(row * 16 + y)) * wb + (col * 16 + x)) * 3 + c];
                            dst[o++] = f32_to_bf16_bits(v);
                        }
            vhh[p] = row;
            vww[p] = col;
            float sy = (hp > 1) ? row * (side - 1.0f) / (hp - 1) : 0.f;
            float sx = (wp > 1) ? col * (side - 1.0f) / (wp - 1) : 0.f;
            int y0 = (int)std::floor(sy), y1 = std::min(y0 + 1, side - 1);
            float wy = sy - y0;
            int x0 = (int)std::floor(sx), x1 = std::min(x0 + 1, side - 1);
            float wx = sx - x0;
            int ids[4] = {y0 * side + x0, y0 * side + x1, y1 * side + x0, y1 * side + x1};
            float ws[4] = {(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx};
            for (int t = 0; t < 4; ++t) {
                vidx[(size_t)p * 4 + t] = ids[t];
                vwgt[(size_t)p * 4 + t] = ws[t];
            }
        }
        CU_CHECK(cudaMemcpyAsync(d_vpat, pat.data(), (size_t)P * 1536 * 2, cudaMemcpyHostToDevice,
                                 stream));
        CU_CHECK(cudaMemcpyAsync(d_vidx, vidx.data(), (size_t)P * 4 * 4, cudaMemcpyHostToDevice,
                                 stream));
        CU_CHECK(cudaMemcpyAsync(d_vwgt, vwgt.data(), (size_t)P * 4 * 4, cudaMemcpyHostToDevice,
                                 stream));
        CU_CHECK(cudaMemcpyAsync(d_vh, vhh.data(), (size_t)P * 4, cudaMemcpyHostToDevice, stream));
        CU_CHECK(cudaMemcpyAsync(d_vw, vww.data(), (size_t)P * 4, cudaMemcpyHostToDevice, stream));
        load_vision();
        if (!dump_dir.empty()) write_f32("vpatches", d_vpat, (size_t)P * 1536);
        vision_forward(P);
        CU_CHECK(cudaStreamSynchronize(stream));
        img_hp = hp;
        img_wp = wp;
        img_tokens = N;
        img_feat_off = 0;
        if (opts.verbose)
            std::fprintf(stderr, "[engine] image %dx%d -> patches %dx%d (%d tokens)\n", w, h, hp,
                         wp, N);
        return N;
    }

    void vision_forward(int P) {
        const int D = kVisionDim, NH = kVisionHeads, HD = D / NH, INT = kVisionInter;
        const int N = P / 4;
        ensure_scores((size_t)P * P);
        mm(P, D, 1536, d_vpat, 1536, vw.pw, 1536, d_vx, D, false);
        {
            dim3 g((D + 255) / 256, P);
            k_add_bias<<<g, 256, 0, stream>>>(d_vx, vw.pb, P, D);
            k_pos_gather<<<g, 256, 0, stream>>>(d_vb1, vw.posemb, d_vidx, d_vwgt, P, D, 4);
        }
        k_add_bf16<<<(P * D + 255) / 256, 256, 0, stream>>>(d_vx, d_vb1, P * D);
        if (!dump_dir.empty()) write_f32("vinput", d_vx, (size_t)P * D);
        const float eps = 1e-6f;
        const float theta = 10000.f;
        const float scale = 1.0f / sqrtf((float)HD);
        for (int i = 0; i < kVisionDepth; ++i) {
            auto& b = vw.blocks[i];
            k_layernorm<<<P, 256, 0, stream>>>(d_vb1, d_vx, b.ln1w, b.ln1b, D, eps);
            mm(P, 3 * D, D, d_vb1, D, b.qkvw, D, d_vqg, 3 * D, false);
            {
                dim3 g((3 * D + 255) / 256, P);
                k_add_bias<<<g, 256, 0, stream>>>(d_vqg, b.qkvb, P, 3 * D);
            }
            k_split_qkv<<<dim3(NH, P), 64, 0, stream>>>(d_vq, d_vk, d_vv, d_vqg, P, NH, HD);
            k_rope_vision<<<P * 2 * NH, 64, 0, stream>>>(d_vq, d_vk, P, NH, HD, theta, d_vh, d_vw);
            for (int h = 0; h < NH; ++h) {
                k_attn_qk<<<P, 256, 0, stream>>>(d_scores, d_vq, d_vk, P, HD, D, h * HD, scale);
                k_softmax_causal<<<P, 256, 0, stream>>>(d_scores, d_p, P, -1, 1.0f);
                {
                    dim3 g((HD + 63) / 64, P);
                    k_attn_pv<<<g, 64, 0, stream>>>(d_vo, d_p, d_vv, P, HD, D, h * HD);
                }
                CU_CHECK(cudaGetLastError());
            }
            CU_CHECK(cudaGetLastError());
            mm(P, D, D, d_vo, D, b.pow_, D, d_vb2, D, false);
            {
                dim3 g((D + 255) / 256, P);
                k_add_bias<<<g, 256, 0, stream>>>(d_vb2, b.pob, P, D);
            }
            k_add_bf16<<<(P * D + 255) / 256, 256, 0, stream>>>(d_vx, d_vb2, P * D);
            k_layernorm<<<P, 256, 0, stream>>>(d_vb1, d_vx, b.ln2w, b.ln2b, D, eps);
            mm(P, INT, D, d_vb1, D, b.fc1w, D, d_vmlp, INT, false);
            {
                dim3 g((INT + 255) / 256, P);
                k_add_bias<<<g, 256, 0, stream>>>(d_vmlp, b.fc1b, P, INT);
            }
            k_gelu_tanh<<<(P * INT + 255) / 256, 256, 0, stream>>>(d_vmlp, P * INT);
            CU_CHECK(cudaGetLastError());
            mm(P, D, INT, d_vmlp, INT, b.fc2w, INT, d_vb2, D, false);
            {
                dim3 g((D + 255) / 256, P);
                k_add_bias<<<g, 256, 0, stream>>>(d_vb2, b.fc2b, P, D);
            }
            k_add_bf16<<<(P * D + 255) / 256, 256, 0, stream>>>(d_vx, d_vb2, P * D);
            if (!dump_dir.empty()) {
                char vn[32];
                std::snprintf(vn, sizeof(vn), "vblock_%02d", i);
                write_f32(vn, d_vx, (size_t)P * D);
            }
        }
        k_layernorm<<<P, 256, 0, stream>>>(d_vb1, d_vx, vw.mlnw, vw.mlnb, D, eps);
        mm(N, 4 * D, 4 * D, d_vb1, 4 * D, vw.mfc1w, 4 * D, d_vb2, 4 * D, false);
        {
            dim3 g((4 * D + 255) / 256, N);
            k_add_bias<<<g, 256, 0, stream>>>(d_vb2, vw.mfc1b, N, 4 * D);
        }
        k_gelu_erf<<<(N * 4 * D + 255) / 256, 256, 0, stream>>>(d_vb2, N * 4 * D);
        if (img_feat_rows < (size_t)N) {
            if (d_img_feat) CU_CHECK(cudaFree(d_img_feat));
            CU_CHECK(cudaMalloc((void**)&d_img_feat, (size_t)N * kVisionOut * 2));
            img_feat_rows = N;
        }
        mm(N, kVisionOut, 4 * D, d_vb2, 4 * D, vw.mfc2w, 4 * D, d_img_feat, kVisionOut, false);
        {
            dim3 g((kVisionOut + 255) / 256, N);
            k_add_bias<<<g, 256, 0, stream>>>(d_img_feat, vw.mfc2b, N, kVisionOut);
        }
        CU_CHECK(cudaGetLastError());
    }

    void forward(const std::vector<int32_t>& ids, int S, int pos0, bool prefill,
                 const std::vector<int32_t>* pos3 = nullptr, int rope_scalar = -1) {
        const int H = cfg.hidden, HX = H * cfg.hc;
        stat_miss = stat_lookup = 0;
        t_stage_cpu = 0;
        pos_ptr = nullptr;
        pos_scalar = (rope_scalar >= 0) ? rope_scalar : pos0;
        if (pos3) {
            CU_CHECK(cudaMemcpyAsync(d_pos3, pos3->data(), (size_t)3 * S * 4,
                                     cudaMemcpyHostToDevice, stream));
            pos_ptr = d_pos3;
        }
        if (time_it) cudaEventRecord(ev_a, stream);
        CU_CHECK(cudaMemcpyAsync(d_ids, ids.data(), S * 4, cudaMemcpyHostToDevice, stream));
        {
            dim3 g(8, S);
            k_embed_hyper<<<g, 256, 0, stream>>>(d_h, tok_embed, d_ids, S, H);
        }
        if (img_tokens > 0 && img_feat_off < img_tokens) {
            int t = 0;
            while (t < S) {
                if (ids[t] == kImageToken) {
                    int n = 1;
                    while (t + n < S && ids[t + n] == kImageToken) ++n;
                    int avail = img_tokens - img_feat_off;
                    int take = std::min(n, avail);
                    if (take > 0) {
                        dim3 g((H + 255) / 256, take);
                        k_fill_image_rows<<<g, 256, 0, stream>>>(
                            d_h, d_img_feat + (size_t)img_feat_off * kVisionOut, t, take, H);
                        img_feat_off += take;
                    }
                    t += n;
                } else {
                    ++t;
                }
            }
        }
        if (!dump_dir.empty()) write_f32("embed", d_h, (size_t)S * HX);
        for (int li = 0; li < cfg.layers; ++li) {
            auto& L = layers[li];
            dbg_layer = li;
            if (li == cfg.ple_layer) ple_layer(li, S, ids, pos0);
            dbg_block = 1;
            if (li == 0 && !dump_dir.empty()) write_f32("L0_h_pre", d_h, (size_t)S * HX);
            hyper_prepare(L.h1, S);
            if (li == 0 && !dump_dir.empty()) write_f32("L0_mixed_attn", d_mixed, (size_t)S * H);

            if (L.is_full) attn_layer(li, L, S, pos0, prefill);
            else gdn_layer(li, L, S);
            if (li == 0 && !dump_dir.empty()) write_f32("L0_block_attn", d_block, (size_t)S * H);
            hyper_inject(L.h1, S, d_block);
            if (li == 0 && !dump_dir.empty()) write_f32("L0_h_after_attn", d_h, (size_t)S * HX);
            dbg_block = 2;
            hyper_prepare(L.h2, S);
            if (li == 0 && !dump_dir.empty()) write_f32("L0_mixed_mlp", d_mixed, (size_t)S * H);
            moe_layer(li, L, S);
            if (li == 0 && !dump_dir.empty()) write_f32("L0_block_moe", d_moe, (size_t)S * H);
            hyper_inject(L.h2, S, d_moe);
            if (!dump_dir.empty()) {
                char name[32];
                std::snprintf(name, sizeof(name), "layer_%02d", li);
                write_f32(name, d_h, (size_t)S * HX);
            }
        }
        if (time_it) {
            cudaEventRecord(ev_b, stream);
        }
        // final mixer
        CU_CHECK(cudaMemcpyAsync(d_hyper, d_h, (size_t)S * HX * 2, cudaMemcpyDeviceToDevice, stream));
        k_rmsnorm<<<S, 256, 0, stream>>>(d_hn, d_h, mixer.norm, HX, H, cfg.eps);
        mm_w(S, cfg.hc_low, HX, d_hn, HX, mixer.down, d_lr, cfg.hc_low, false);
        int n = S * cfg.hc_low;
        k_scale_silu<<<(n + 255) / 256, 256, 0, stream>>>(d_lr, n, 1.f / cfg.hc);
        mm_w(S, HX, cfg.hc_low, d_lr, cfg.hc_low, mixer.up, d_mix, HX, false);
        k_sigmoid_inplace<<<(S * HX + 255) / 256, 256, 0, stream>>>(d_mix, S * HX);
        k_hyper_mix<<<S, 256, 0, stream>>>(d_final, d_hn, d_mix, H, cfg.hc);
        // lm_head for last token
        const bf16* xlast = d_final + (size_t)(S - 1) * H;
        mm_w(1, cfg.vocab, H, xlast, H, lm_head, d_logits, cfg.vocab, true);
        CU_CHECK(cudaGetLastError());
        CU_CHECK(cudaMemcpyAsync(last_logits.data(), d_logits, (size_t)cfg.vocab * 4,
                                 cudaMemcpyDeviceToHost, stream));
        CU_CHECK(cudaStreamSynchronize(stream));
        if (time_it) {
            cudaEventRecord(ev_c, stream);
            cudaEventSynchronize(ev_c);
            float ms_layers = 0, ms_tail = 0;
            cudaEventElapsedTime(&ms_layers, ev_a, ev_b);
            cudaEventElapsedTime(&ms_tail, ev_b, ev_c);
            std::fprintf(stderr,
                         "[time] layers=%.1fms tail=%.1fms  experts: %d lookups %d misses, stage_cpu=%.1fms\n",
                         ms_layers, ms_tail, stat_lookup, stat_miss, t_stage_cpu);
        }
        // update ngram history / eos tracking
        int64_t last_eos = eos_pos;
        for (int t = 0; t < S; ++t)
            if (ids[t] == kEosTokenId) last_eos = pos0 + t;
        eos_pos = last_eos;
        if (S >= 2) {
            hist[0] = ids[S - 2];
            hist[1] = ids[S - 1];
        } else {
            hist[0] = hist[1];
            hist[1] = ids[0];
        }
    }
};

// ---------------------------------------------------------------------------
// facade
// ---------------------------------------------------------------------------
Qwen4Engine::Qwen4Engine(const Options& opts) : impl_(new Impl(opts)) {}
Qwen4Engine::~Qwen4Engine() = default;

int Qwen4Engine::vocab() const { return impl_->cfg.vocab; }

void Qwen4Engine::Impl::prefill_prompt(const std::vector<int32_t>& ids, bool reset) {
    if (reset) {
        reset_state();
        img_feat_off = 0;
    }
    int n_img = 0;
    for (auto id : ids) n_img += (id == kImageToken) ? 1 : 0;
    std::vector<int32_t> pos3;
    int final_cur = 0;
    bool mm = n_img > 0;
    if (mm && !reset)
        throw std::runtime_error("image prompts must start from prefill(), not prefill_continue()");
    if (mm) {
        if (img_tokens <= 0)
            throw std::runtime_error("prompt contains image tokens but no image was set");
        if (n_img != img_tokens)
            throw std::runtime_error("image token count mismatch (" + std::to_string(n_img) + " vs " +
                                     std::to_string(img_tokens) + ")");
        const int S = (int)ids.size();
        pos3.resize((size_t)3 * S);
        int cur = 0, i = 0;
        const int W2 = img_wp / 2;
        while (i < S) {
            if (ids[i] == kImageToken) {
                int n = 0;
                while (i + n < S && ids[i + n] == kImageToken) ++n;
                for (int j = 0; j < n; ++j) {
                    int r = j / W2, c = j % W2;
                    pos3[(size_t)0 * S + i + j] = cur;
                    pos3[(size_t)1 * S + i + j] = cur + r;
                    pos3[(size_t)2 * S + i + j] = cur + c;
                }
                cur += std::max(img_hp, img_wp) / 2;
                i += n;
            } else {
                pos3[(size_t)0 * S + i] = cur;
                pos3[(size_t)1 * S + i] = cur;
                pos3[(size_t)2 * S + i] = cur;
                ++cur;
                ++i;
            }
        }
        final_cur = cur;
    }
    size_t off = 0;
    const int Sall = (int)ids.size();
    if (pos + Sall <= opts.max_ctx) {
        for (size_t i = 0; i < kv_.size(); ++i) ensure_kv((int)i, pos + Sall);
    }
    while (off < ids.size()) {
        int n = (int)std::min<size_t>(maxS, ids.size() - off);
        if (pos + n > opts.max_ctx)
            throw ContextLengthError("prompt exceeds context window (" +
                                     std::to_string(pos + n) + " > " +
                                     std::to_string(opts.max_ctx) + " tokens)");
        std::vector<int32_t> chunk(ids.begin() + off, ids.begin() + off + n);
        const std::vector<int32_t>* pc = nullptr;
        std::vector<int32_t> tmp;
        if (mm) {
            tmp.resize((size_t)3 * n);
            for (int g = 0; g < 3; ++g)
                std::memcpy(tmp.data() + (size_t)g * n, pos3.data() + (size_t)g * Sall + off,
                            (size_t)n * 4);
            pc = &tmp;
        }
        forward(chunk, n, pos, true, pc);
        pos += n;
        off += n;
    }
    rope_next = mm ? final_cur : pos;
}

    // Score the current chunk's final hidden rows: lm_head on kEvalSlice-row slices,
    // then k_nll_rows against the caller-provided next-token ids. Host NLL out.
    void Qwen4Engine::Impl::score_final_rows(int S, const int32_t* host_targets,
                                             float* host_nll) {
        const int V = cfg.vocab, H = cfg.hidden;
        if (!d_lm_out)
            CU_CHECK(cudaMalloc((void**)&d_lm_out, (size_t)kEvalSlice * V * 4));
        CU_CHECK(cudaMemcpyAsync(d_targets, host_targets, (size_t)S * 4, cudaMemcpyHostToDevice,
                                 stream));
        for (int row0 = 0; row0 < S; row0 += kEvalSlice) {
            int rows = std::min(kEvalSlice, S - row0);
            int rows4 = (rows + 3) & ~3;
            rows4 = std::min(rows4, maxS - row0);  // keep d_final reads in bounds
            mm_w(rows4, V, H, d_final + (size_t)row0 * H, H, lm_head, d_lm_out, V, true);
            k_nll_rows<<<rows, 256, 0, stream>>>(d_nll + row0, d_lm_out, d_targets + row0, V, V);
        }
        CU_CHECK(cudaMemcpyAsync(host_nll, d_nll, (size_t)S * 4, cudaMemcpyDeviceToHost, stream));
        CU_CHECK(cudaStreamSynchronize(stream));
    }

    // Teacher-forced scoring of a text chunk; returns per-position NLL.
    std::vector<float> Qwen4Engine::Impl::score_prompt(const std::vector<int32_t>& ids,
                                                       const std::vector<int32_t>& next_ids,
                                                       bool reset) {
        if (ids.size() != next_ids.size())
            throw std::runtime_error("score: ids/next_ids size mismatch");
        if (maxS % 4) throw std::runtime_error("score requires max_prefill % 4 == 0");
        for (int32_t id : ids)
            if (id == kImageToken) throw std::runtime_error("score supports text tokens only");
        if (reset) {
            reset_state();
            img_feat_off = 0;
        }
        std::vector<float> out(ids.size(), 0.f);
        size_t off = 0;
        while (off < ids.size()) {
            int n = (int)std::min<size_t>(maxS, ids.size() - off);
            if (pos + n > opts.max_ctx)
                throw ContextLengthError("score exceeds context window (" +
                                         std::to_string(pos + n) + " > " +
                                         std::to_string(opts.max_ctx) + " tokens)");
            std::vector<int32_t> chunk(ids.begin() + off, ids.begin() + off + n);
            forward(chunk, n, pos, true, nullptr);
            std::vector<int32_t> tgt(next_ids.begin() + off, next_ids.begin() + off + n);
            score_final_rows(n, tgt.data(), out.data() + off);
            pos += n;
            off += n;
        }
        rope_next = pos;
        return out;
    }

void Qwen4Engine::prefill(const std::vector<int32_t>& ids) {
    if (ids.empty()) throw std::runtime_error("empty prompt");
    impl_->prefill_prompt(ids, true);
}

void Qwen4Engine::prefill_continue(const std::vector<int32_t>& ids) {
    if (ids.empty()) return;
    impl_->prefill_prompt(ids, false);
}

std::vector<float> Qwen4Engine::score_chunk(const std::vector<int32_t>& ids,
                                            const std::vector<int32_t>& next_ids) {
    if (ids.empty()) throw std::runtime_error("score_chunk: empty input");
    return impl_->score_prompt(ids, next_ids, true);
}

std::vector<float> Qwen4Engine::score_continue(const std::vector<int32_t>& ids,
                                               const std::vector<int32_t>& next_ids) {
    if (ids.empty()) throw std::runtime_error("score_continue: empty input");
    return impl_->score_prompt(ids, next_ids, false);
}

std::shared_ptr<Qwen4Engine::ContextSnapshot> Qwen4Engine::save_snapshot() {
    return impl_->save_snapshot_impl();
}

void Qwen4Engine::load_snapshot(const std::shared_ptr<ContextSnapshot>& snap) {
    impl_->load_snapshot_impl(snap);
}

size_t Qwen4Engine::snapshot_bytes(const ContextSnapshot& snap) const { return snap.total; }

void Qwen4Engine::decode_step(int32_t token) {
    if (impl_->pos >= impl_->maxCtx)
        throw ContextLengthError("context window exhausted (" + std::to_string(impl_->pos) +
                                 " >= " + std::to_string(impl_->maxCtx) + " tokens)");
    impl_->forward({token}, 1, impl_->pos, false, nullptr, impl_->rope_next);
    impl_->pos += 1;
    impl_->rope_next += 1;
}

int Qwen4Engine::set_image(const std::string& path) { return impl_->set_image(path); }

void Qwen4Engine::dump_vision_features(const std::string& path) const {
    if (!impl_->d_img_feat || impl_->img_tokens <= 0) throw std::runtime_error("no image features");
    size_t n = (size_t)impl_->img_tokens * 2048;
    std::vector<bf16> buf(n);
    CU_CHECK(cudaMemcpy(buf.data(), impl_->d_img_feat, n * 2, cudaMemcpyDeviceToHost));
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        uint16_t bits;
        std::memcpy(&bits, &buf[i], 2);
        out[i] = bf16_bits_to_f32(bits);
    }
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    std::fwrite(out.data(), 4, n, f);
    std::fclose(f);
}

int Qwen4Engine::position() const { return impl_->pos; }

void Qwen4Engine::set_layer_dump(const std::string& dir) { impl_->dump_dir = dir; }

const std::vector<float>& Qwen4Engine::last_logits() const { return impl_->last_logits; }

int32_t Qwen4Engine::sample(bool greedy, float temperature, int top_k, float top_p,
                            uint64_t* rng) const {
    const auto& lg = impl_->last_logits;
    int V = impl_->cfg.vocab;
    if (greedy) {
        int best = 0;
        for (int i = 1; i < V; ++i)
            if (lg[i] > lg[best]) best = i;
        return best;
    }
    std::vector<int> idx(V);
    for (int i = 0; i < V; ++i) idx[i] = i;
    float t = std::max(temperature, 1e-5f);
    std::vector<float> p(V);
    float mx = -INFINITY;
    for (int i = 0; i < V; ++i) mx = std::max(mx, lg[i]);
    double sum = 0;
    for (int i = 0; i < V; ++i) {
        p[i] = std::exp((lg[i] - mx) / t);
        sum += p[i];
    }
    for (int i = 0; i < V; ++i) p[i] = (float)(p[i] / sum);
    int k = std::min(top_k > 0 ? top_k : V, V);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return p[a] > p[b]; });
    idx.resize(k);
    // nucleus (top-p) truncation over the top-k set
    double csum = 0;
    for (int i : idx) csum += p[i];
    if (top_p > 0.f && top_p < 1.f) {
        double acc = 0;
        int keep = 0;
        for (int i : idx) {
            acc += p[i];
            ++keep;
            if (acc >= top_p * csum) break;
        }
        idx.resize(std::max(1, keep));
    }
    double norm = 0;
    for (int i : idx) norm += p[i];
    double acc = 0;
    std::mt19937_64 gen(rng ? *rng : 0x9E3779B97F4A7C15ull);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double r = dist(gen) * norm;
    int chosen = idx.back();
    for (int i : idx) {
        acc += p[i];
        if (r <= acc) { chosen = i; break; }
    }
    if (rng) *rng = gen();
    return chosen;
}

std::vector<int32_t> Qwen4Engine::apply_chat_prefix_ids(const std::vector<int32_t>& user_ids,
                                                        const std::vector<int32_t>& im_start,
                                                        const std::vector<int32_t>& im_end,
                                                        const std::vector<int32_t>& assistant_ids) {
    (void)im_start;
    (void)im_end;
    (void)assistant_ids;
    return user_ids;
}

}  // namespace q4eng
