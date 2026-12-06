#pragma once
// Qwen4 PLE n-gram hashing and row addressing (build-time spec from checkpoint tensors).
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "safetensors.hpp"

namespace q4eng {

constexpr int64_t kEosTokenId = 248044;  // <|endoftext|>

// Matches Qwen4MoeTextNGramEmbedding:
//   heads = (ngram_size - 1) * heads_per_ngram
//   mixed = XOR_p (shifted_token[p] * multipliers[p])   (int64 wraparound)
//   idx   = torch.remainder(mixed, head_vocab_size) + head_offset
struct NgramSpec {
    int64_t ngram_size = 3;
    int64_t heads_per_ngram = 8;
    int64_t ngram_heads = 16;
    int64_t context_len = 2;
    std::vector<int64_t> multipliers;       // [ngram_size]
    std::vector<int64_t> head_vocab_sizes;  // [heads]
    std::vector<int64_t> head_offsets;      // [heads]
    float weight_scale = 1.0f;              // scalar BF16 dequant scale
    int64_t total_rows = 0;                 // padded embedding rows
    int64_t rows_per_shard = 0;
    std::vector<std::string> shard_names;   // [n_shards]

    struct Addr {
        int shard = -1;         // index into shard_names
        int64_t local_row = 0;  // row within shard tensor
        uint64_t byte_offset = 0;  // absolute byte offset in the shard file (if store given)
    };

    static NgramSpec from_store(const TensorStore& store) {
        const std::string prefix = "model.language_model.layers.1.ple.ple_embedding.";
        NgramSpec s;
        const auto& cfg = store.config().at("text_config");
        s.ngram_size = cfg.at("ngram_size").get<int64_t>();
        s.heads_per_ngram = cfg.at("heads_per_ngram").get<int64_t>();
        s.ngram_heads = (s.ngram_size - 1) * s.heads_per_ngram;
        s.context_len = s.ngram_size - 1;

        const auto& m = store.info(prefix + "layer_multipliers");
        const auto& vs = store.info(prefix + "ngram_heads_vocab_sizes");
        const auto& os = store.info(prefix + "ngram_heads_offsets");
        const auto& sc = store.info(prefix + "ngram_embedding.weight_scale");
        if (m.dtype != DType::I64 || vs.dtype != DType::I64 || os.dtype != DType::I64)
            throw std::runtime_error("unexpected ngram spec dtype");
        s.multipliers.assign(reinterpret_cast<const int64_t*>(store.data(m.name)),
                             reinterpret_cast<const int64_t*>(store.data(m.name)) + m.numel());
        s.head_vocab_sizes.assign(reinterpret_cast<const int64_t*>(store.data(vs.name)),
                                  reinterpret_cast<const int64_t*>(store.data(vs.name)) + vs.numel());
        s.head_offsets.assign(reinterpret_cast<const int64_t*>(store.data(os.name)),
                              reinterpret_cast<const int64_t*>(store.data(os.name)) + os.numel());
        if (sc.nbytes == 2) {
            uint16_t raw;
            std::memcpy(&raw, store.data(sc.name), 2);
            s.weight_scale = bf16_to_f32(raw);
        } else if (sc.nbytes == 4) {
            std::memcpy(&s.weight_scale, store.data(sc.name), 4);
        } else {
            throw std::runtime_error("unexpected ngram weight_scale size");
        }
        if (static_cast<int64_t>(s.multipliers.size()) != s.ngram_size) throw std::runtime_error("multiplier size");

        // Discover shard tensors (shard_0 .. shard_{n-1}) and their row counts.
        s.rows_per_shard = -1;
        for (int k = 0;; ++k) {
            const std::string name = store.is_q4e()
                                         ? ("__ngram_shard_" + std::to_string(k))
                                         : (prefix + "ngram_embedding.shard_" + std::to_string(k) +
                                            ".weight");
            if (!store.has(name)) break;
            const auto& ti = store.info(name);
            if (ti.shape.size() != 2 || ti.shape[1] != 128) throw std::runtime_error("bad ngram shard shape");
            if (ti.dtype != DType::F8E4M3) throw std::runtime_error("bad ngram shard dtype");
            if (s.rows_per_shard < 0) s.rows_per_shard = ti.shape[0];
            s.shard_names.push_back(name);
            s.total_rows += ti.shape[0];
        }
        if (s.shard_names.empty()) throw std::runtime_error("no ngram shards found");

        // The padded table must cover every head's vocabulary range.
        int64_t max_end = 0;
        for (size_t h = 0; h < s.head_offsets.size(); ++h)
            max_end = std::max(max_end, s.head_offsets[h] + s.head_vocab_sizes[h]);
        if (max_end > s.total_rows) throw std::runtime_error("ngram table smaller than head ranges");
        return s;
    }

    // global row -> shard/local addressing.
    Addr address(int64_t row, const TensorStore& store) const {
        if (row < 0 || row >= total_rows) throw std::runtime_error("ngram row out of range");
        Addr a;
        a.shard = static_cast<int>(row / rows_per_shard);
        if (a.shard >= static_cast<int>(shard_names.size())) throw std::runtime_error("ngram shard out of range");
        a.local_row = row % rows_per_shard;
        const auto& ti = store.info(shard_names[a.shard]);
        if (a.local_row >= ti.shape[0]) throw std::runtime_error("ngram row beyond shard rows");
        a.byte_offset = ti.file_offset + static_cast<uint64_t>(a.local_row) * 128;
        return a;
    }

    static inline int64_t wrap_mul(int64_t token, int64_t mult) {
        return static_cast<int64_t>(static_cast<uint64_t>(token) * static_cast<uint64_t>(mult));
    }

    // Compute the 16 head indices for one output position.
    //   shifted[s] is the token s steps back (EOS outside the segment).
    // Order: bigram heads (h=0..7) then trigram heads (h=8..15).
    inline void indices_for_position(const int64_t shifted[3], int64_t out[16]) const {
        for (int64_t ngram = 2; ngram <= ngram_size; ++ngram) {
            const int64_t start = (ngram - 2) * heads_per_ngram;
            uint64_t mixed = 0;
            for (int64_t p = 0; p < ngram; ++p)
                mixed ^= static_cast<uint64_t>(wrap_mul(shifted[p], multipliers[p]));
            for (int64_t j = 0; j < heads_per_ngram; ++j) {
                const int64_t h = start + j;
                int64_t rem = static_cast<int64_t>(mixed % static_cast<uint64_t>(head_vocab_sizes[h]));
                if (rem < 0) rem += head_vocab_sizes[h];
                out[h] = rem + head_offsets[h];
            }
        }
    }

    // Batch lookup for a token stream.
    //   ids: token ids of the chunk being processed (positions [0, n)).
    //   history: up to context_len previous tokens (EOS fill at segment start).
    //   eos_pos: position (relative to the whole segment) of the last EOS strictly before the
    //            first token of `ids`, or -1.
    // Mirrors _shift_right_ignore_eos: a shifted token crossing the segment start (last EOS)
    // is replaced by EOS.
    std::vector<std::array<int64_t, 16>> lookup(const std::vector<int64_t>& ids,
                                                const int64_t history[2],
                                                int64_t base_pos,
                                                int64_t eos_pos) const {
        std::vector<std::array<int64_t, 16>> out(ids.size());
        int64_t last_eos = eos_pos;
        for (size_t i = 0; i < ids.size(); ++i) {
            const int64_t pos = base_pos + static_cast<int64_t>(i);
            const int64_t segment_start = last_eos + 1;
            int64_t shifted[3] = {0, 0, 0};
            for (int64_t sh = 0; sh < ngram_size; ++sh) {
                int64_t v;
                if (pos - sh >= segment_start) {
                    const int64_t j = static_cast<int64_t>(i) - sh;  // index into ids
                    if (j >= 0) {
                        v = ids[static_cast<size_t>(j)];
                    } else {
                        v = history[2 + j];
                    }
                } else {
                    v = kEosTokenId;
                }
                shifted[sh] = v;
            }
            indices_for_position(shifted, out[i].data());
            if (ids[i] == kEosTokenId) last_eos = pos;
        }
        return out;
    }
};

}  // namespace q4eng
