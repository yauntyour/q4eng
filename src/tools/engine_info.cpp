// q4info: weight-store / n-gram index inspection and cross-checking tool.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "core/ngram_index.hpp"
#include "core/safetensors.hpp"

using namespace q4eng;

static float fp8_e4m3_to_f32(uint8_t v) {
    const uint32_t s = v >> 7;
    const uint32_t e = (v >> 3) & 0xF;
    const uint32_t m = v & 0x7;
    float val;
    if (e == 0) {
        val = (static_cast<float>(m) / 8.0f) * std::exp2(-6.0f);
    } else if (e == 15 && m == 7) {
        val = std::nanf("");
    } else {
        val = (1.0f + static_cast<float>(m) / 8.0f) * std::exp2(static_cast<float>(e) - 7.0f);
    }
    return s ? -val : val;
}

static std::vector<int64_t> parse_ids(const std::string& s) {
    std::vector<int64_t> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        if (j > i) out.push_back(std::stoll(s.substr(i, j - i)));
        i = j + 1;
    }
    return out;
}

static void cmd_info(const TensorStore& store) {
    const auto& cfg = store.config();
    const auto& tcfg = cfg.at("text_config");
    std::printf("model_dir: %s\n", store.dir().string().c_str());
    std::printf("hidden=%lld layers=%lld experts=%lld top_k=%lld vocab=%lld\n",
                (long long)tcfg.at("hidden_size").get<int64_t>(),
                (long long)tcfg.at("num_hidden_layers").get<int64_t>(),
                (long long)tcfg.at("num_experts").get<int64_t>(),
                (long long)tcfg.at("num_experts_per_tok").get<int64_t>(),
                (long long)tcfg.at("vocab_size").get<int64_t>());
    std::printf("shards=%zu tensors=%zu\n", store.file_names().size(), store.tensors().size());

    std::map<std::string, double> bytes;
    std::map<std::string, int> counts;
    auto bucket = [](const std::string& n) -> std::string {
        if (n.find("ngram_embedding.shard") != std::string::npos) return "ngram_table";
        if (n.find("ngram") != std::string::npos || n.find(".ple.") != std::string::npos) return "ple";
        if (n.rfind("mtp", 0) == 0) return "mtp";
        if (n.find("visual") != std::string::npos) return "vision";
        if (n.find(".experts.") != std::string::npos) return "moe_experts";
        if (n.find("lm_head") != std::string::npos) return "lm_head";
        if (n.find("embed_tokens") != std::string::npos) return "token_embed";
        if (n.find("linear_attn") != std::string::npos) return "gdn";
        if (n.find("self_attn") != std::string::npos) return "attn";
        if (n.find("hyper_connection") != std::string::npos) return "hyperconn";
        if (n.find("shared_expert") != std::string::npos) return "shared";
        if (n.find(".mlp.gate") != std::string::npos) return "router";
        return "other";
    };
    for (const auto& [name, ti] : store.tensors()) {
        bytes[bucket(name)] += static_cast<double>(ti.nbytes);
        counts[bucket(name)] += 1;
    }
    double total = 0;
    for (auto& [k, v] : bytes) total += v;
    std::printf("total data: %.3f GB\n", total / 1e9);
    for (auto& [k, v] : bytes) {
        std::printf("  %-14s %8.3f GB  %6d tensors\n", k.c_str(), v / 1e9, counts[k]);
    }
}

static void cmd_ngram(const TensorStore& store) {
    NgramSpec spec = NgramSpec::from_store(store);
    const auto& cfg = store.config().at("text_config");
    std::printf("ngram_size=%lld heads_per_ngram=%lld ngram_heads=%lld context_len=%lld\n",
                (long long)spec.ngram_size, (long long)spec.heads_per_ngram,
                (long long)spec.ngram_heads, (long long)spec.context_len);
    std::printf("total_rows=%lld rows_per_shard=%lld shards=%zu scale=%.8g\n",
                (long long)spec.total_rows, (long long)spec.rows_per_shard,
                spec.shard_names.size(), (double)spec.weight_scale);
    std::printf("multipliers:");
    for (auto m : spec.multipliers) std::printf(" %lld", (long long)m);
    std::printf("\n");
    for (size_t h = 0; h < spec.head_vocab_sizes.size(); ++h) {
        std::printf("  head %2zu: vocab=%lld offset=%lld\n", h,
                    (long long)spec.head_vocab_sizes[h], (long long)spec.head_offsets[h]);
    }
    (void)cfg;
}

static void cmd_probe(const TensorStore& store, const std::vector<int64_t>& ids, int64_t base_pos,
                      int64_t eos_pos, int64_t hist0, int64_t hist1, int64_t row) {
    NgramSpec spec = NgramSpec::from_store(store);
    const int64_t history[2] = {hist0, hist1};
    auto out = spec.lookup(ids, history, base_pos, eos_pos);
    std::printf("{\"base_pos\":%lld,\"eos_pos\":%lld,\"history\":[%lld,%lld],\"positions\":[",
                (long long)base_pos, (long long)eos_pos, (long long)hist0, (long long)hist1);
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) std::printf(",");
        std::printf("{\"token\":%lld,\"ids\":[", (long long)ids[i]);
        for (int h = 0; h < spec.ngram_heads; ++h) {
            if (h) std::printf(",");
            std::printf("%lld", (long long)out[i][h]);
        }
        std::printf("]}");
    }
    std::printf("]}\n");

    if (row >= 0) {
        auto addr = spec.address(row, store);
        const auto& ti = store.info(spec.shard_names[addr.shard]);
        const uint8_t* p = store.data_at(ti, static_cast<uint64_t>(addr.local_row) * 128);
        std::printf("row=%lld -> shard=%d local=%lld file_off=%llu first8=", (long long)row, addr.shard,
                    (long long)addr.local_row, (unsigned long long)addr.byte_offset);
        for (int i = 0; i < 8; ++i) {
            float v = fp8_e4m3_to_f32(p[i]) * spec.weight_scale;
            std::printf("%.5f ", (double)v);
        }
        std::printf("\n");
    }
}

int main(int argc, char** argv) {
    std::string model, cmd = "info", tokens, hist;
    int64_t base_pos = 0, eos_pos = -1, hist0 = kEosTokenId, hist1 = kEosTokenId, row = -1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") model = next();
        else if (a == "info") cmd = "info";
        else if (a == "ngram") cmd = "ngram";
        else if (a == "probe") cmd = "probe";
        else if (a == "--tokens") tokens = next();
        else if (a == "--base-pos") base_pos = std::stoll(next());
        else if (a == "--eos-pos") eos_pos = std::stoll(next());
        else if (a == "--history") { hist = next(); }
        else if (a == "--row") row = std::stoll(next());
    }
    if (model.empty()) {
        std::fprintf(stderr,
                     "usage: q4info --model DIR [info | ngram | probe --tokens 1,2 --history a,b "
                     "--base-pos N --eos-pos N --row R]\n");
        return 2;
    }
    try {
        TensorStore store;
        store.open(model);
        if (cmd == "info") cmd_info(store);
        else if (cmd == "ngram") cmd_ngram(store);
        else if (cmd == "probe") {
            auto ids = parse_ids(tokens);
            if (!hist.empty()) {
                auto hv = parse_ids(hist);
                if (hv.size() >= 1) hist0 = hv[0];
                if (hv.size() >= 2) hist1 = hv[1];
            }
            cmd_probe(store, ids, base_pos, eos_pos, hist0, hist1, row);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
