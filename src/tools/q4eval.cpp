// q4eval: teacher-forced BPB / perplexity evaluation for the Q4E engine.
//
// Protocol (engine-bpb-1):
//   * corpus files are plain UTF-8; the built-in tokenizer must round-trip them
//     byte-exactly, otherwise the run aborts (the BPB denominator depends on it);
//   * tokens are processed in non-overlapping windows of --window tokens, each
//     window starting from a fresh context, inside a window in --prefill-chunk
//     pieces via score_chunk/score_continue (prefill W8A8 numerics);
//   * every position with a next token contributes -ln p(next token);
//   * BPB = nll_nats / (ln 2 * UTF-8 bytes of the predicted tokens).
//
// Both expert-source arms (int4 / fp8) share the same INT8 core, so the numbers
// are engine BPB, not the upstream checkpoint BPB; only the routed-expert source
// differs between arms.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/engine.hpp"
#include "nlohmann/json.hpp"
#include "tokenizer/tokenizer.hpp"

using namespace q4eng;

namespace {

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) throw std::runtime_error("cannot open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

double host_logsumexp(const std::vector<float>& lg) {
    float mx = -INFINITY;
    for (float v : lg) mx = std::max(mx, v);
    double s = 0.0;
    for (float v : lg) s += std::exp((double)v - (double)mx);
    return (double)mx + std::log(s);
}

struct Stats {
    std::string path;
    uint64_t tokens = 0, scored = 0, bytes = 0;
    double nll = 0.0, secs = 0.0;
    double check_max = 0.0;
    uint64_t check_rows = 0;

    double nll_per_token() const { return scored ? nll / (double)scored : 0.0; }
    double ppl() const { return scored ? std::exp(nll_per_token()) : 0.0; }
    double bpb() const { return bytes ? nll / (std::log(2.0) * (double)bytes) : 0.0; }

    void add(const Stats& o) {
        tokens += o.tokens;
        scored += o.scored;
        bytes += o.bytes;
        nll += o.nll;
        secs += o.secs;
        check_max = std::max(check_max, o.check_max);
        check_rows += o.check_rows;
    }
};

nlohmann::json stats_json(const Stats& s, bool with_path) {
    nlohmann::json j;
    if (with_path) j["path"] = s.path;
    j["tokens"] = s.tokens;
    j["scored"] = s.scored;
    j["bytes"] = s.bytes;
    j["nll_nats"] = s.nll;
    j["nll_per_token"] = s.nll_per_token();
    j["ppl"] = s.ppl();
    j["bpb"] = s.bpb();
    j["sec"] = s.secs;
    if (s.check_rows) {
        j["check_rows"] = s.check_rows;
        j["check_max_delta"] = s.check_max;
    }
    return j;
}

void print_stats(const Stats& s, const std::string& label) {
    std::printf("%s: tokens=%llu scored=%llu bytes=%llu nll=%.6f nll/tok=%.6f ppl=%.4f bpb=%.6f "
                "(%.1fs)\n",
                label.c_str(), (unsigned long long)s.tokens, (unsigned long long)s.scored,
                (unsigned long long)s.bytes, s.nll, s.nll_per_token(), s.ppl(), s.bpb(), s.secs);
    if (s.check_rows)
        std::printf("  check: %llu chunk rows, max |gemv - w8a8| = %.2e nats\n",
                    (unsigned long long)s.check_rows, s.check_max);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model = "weights", source = "int4", json_out, tok_path;
    std::vector<std::string> corpus;
    int window = 8192, chunk = 2048, cache_gb = 8;
    long long max_tokens = 0;
    bool check = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model")
            model = next();
        else if (a == "--corpus") {
            while (i + 1 < argc && argv[i + 1][0] != '-') corpus.push_back(argv[++i]);
        } else if (a == "--window")
            window = std::stoi(next());
        else if (a == "--prefill-chunk")
            chunk = std::stoi(next());
        else if (a == "--expert-source")
            source = next();
        else if (a == "--expert-cache-gb")
            cache_gb = std::stoi(next());
        else if (a == "--max-tokens")
            max_tokens = std::stoll(next());
        else if (a == "--json-out")
            json_out = next();
        else if (a == "--tokenizer")
            tok_path = next();
        else if (a == "--no-check")
            check = false;
        else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (corpus.empty()) {
        std::fprintf(stderr,
                     "usage: q4eval --model DIR --corpus FILE... [--window N] [--prefill-chunk N]\n"
                     "              [--expert-source int4|fp8] [--expert-cache-gb N]\n"
                     "              [--max-tokens N] [--json-out FILE] [--no-check]\n");
        return 2;
    }
    if (source != "int4" && source != "fp8" && source != "nvfp4") {
        std::fprintf(stderr, "--expert-source must be int4, fp8 or nvfp4\n");
        return 2;
    }
    if (chunk < 4 || chunk % 4) {
        std::fprintf(stderr, "--prefill-chunk must be a multiple of 4 (score path requirement)\n");
        return 2;
    }
    if (window < 2) {
        std::fprintf(stderr, "--window must be >= 2\n");
        return 2;
    }

    try {
        BPETokenizer tok;
        bool tok_ok = false;
        if (!tok_path.empty()) {
            tok_ok = tok.load(tok_path);
        } else {
            tok_ok = tok.load(model + "/tokenizer-compat/tokenizer.json") ||
                     tok.load(model + "/tokenizer.json");
        }
        if (!tok_ok) throw std::runtime_error("cannot load tokenizer.json under " + model);

        // Per-token raw UTF-8 byte lengths for the BPB denominator (byte-level BPE).
        std::vector<uint32_t> blen(tok.vocab_size());
        for (size_t i = 0; i < blen.size(); ++i) blen[i] = (uint32_t)tok.decode_one((int32_t)i).size();

        std::printf("q4eval - engine BPB baseline (teacher-forced, prefill W8A8 numerics)\n");
        std::printf("expert_source=%s window=%d chunk=%d cache=%dGB model=%s\n", source.c_str(),
                    window, chunk, cache_gb, model.c_str());
        std::printf(
            "note: engine BPB; the INT8 core is shared by both expert-source arms "
            "(not the upstream checkpoint BPB).\n");
        std::fflush(stdout);

        Qwen4Engine::Options opts;
        opts.model_dir = model;
        opts.max_ctx = window + 8;
        opts.max_prefill = chunk;
        opts.expert_cache_gb = cache_gb;
        const bool fp8 = (source == "fp8");
        opts.use_int4 = (source == "int4");
        opts.expert_source = (source == "nvfp4") ? "nvfp4" : (fp8 ? "fp8" : "auto");
        opts.verbose = true;
        auto te0 = std::chrono::steady_clock::now();
        Qwen4Engine engine(opts);
        std::printf("engine ready in %.1f s\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count());
        std::fflush(stdout);

        Stats total;
        nlohmann::json files = nlohmann::json::array();

        for (const std::string& path : corpus) {
            auto t0 = std::chrono::steady_clock::now();
            std::string text = read_file(path);
            std::vector<int32_t> ids = tok.encode(text);
            if (tok.decode(ids) != text)
                throw std::runtime_error(path +
                                         ": tokenizer round-trip mismatch; corpus must be plain "
                                         "UTF-8 text that re-encodes byte-exactly");
            if (max_tokens > 0 && ids.size() > (size_t)max_tokens) ids.resize((size_t)max_tokens);
            if (ids.size() < 2) {
                std::printf("%s: skipped (fewer than 2 tokens)\n", path.c_str());
                continue;
            }
            const size_t N = ids.size();
            Stats st;
            st.path = path;
            st.tokens = N;

            for (size_t w0 = 0; w0 + 1 < N; w0 += (size_t)window) {
                const size_t w1 = std::min(w0 + (size_t)window, N);
                bool first = true;
                for (size_t c0 = w0; c0 < w1; c0 += (size_t)chunk) {
                    const size_t c1 = std::min(c0 + (size_t)chunk, w1);
                    std::vector<int32_t> cids(ids.begin() + c0, ids.begin() + c1);
                    std::vector<int32_t> tgt(cids.size());
                    for (size_t j = 0; j < cids.size(); ++j) {
                        const size_t g = c0 + j;
                        tgt[j] = (g + 1 < N) ? ids[g + 1] : ids[g];  // dummy for the final token
                    }
                    std::vector<float> nll =
                        first ? engine.score_chunk(cids, tgt) : engine.score_continue(cids, tgt);
                    first = false;
                    for (size_t j = 0; j < nll.size(); ++j) {
                        const size_t g = c0 + j;
                        if (g + 1 >= N) continue;
                        if (!std::isfinite(nll[j]))
                            throw std::runtime_error("non-finite NLL at token " + std::to_string(g));
                        st.nll += (double)nll[j];
                        st.bytes += blen[(size_t)ids[g + 1]];
                        ++st.scored;
                    }
                    // Cross-check this chunk's W8A8-slice NLL against the forward pass's
                    // own last-row GEMV logits (different numerical path, same weights).
                    if (check && c1 < N) {
                        const auto& lg = engine.last_logits();
                        const double nll_gemv = host_logsumexp(lg) - (double)lg[(size_t)ids[c1]];
                        st.check_max =
                            std::max(st.check_max, std::fabs(nll_gemv - (double)nll.back()));
                        ++st.check_rows;
                    }
                }
            }
            st.secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            print_stats(st, st.path);
            files.push_back(stats_json(st, true));
            total.add(st);
        }

        if (corpus.size() > 1) print_stats(total, "total");

        if (!json_out.empty()) {
            nlohmann::json out;
            out["tool"] = "q4eval";
            out["format"] = "engine-bpb-1";
            out["model"] = model;
            out["expert_source"] = source;
            out["window"] = window;
            out["prefill_chunk"] = chunk;
            out["expert_cache_gb"] = cache_gb;
            out["note"] =
                "engine BPB with the INT8 core shared by both expert-source arms; "
                "not the upstream checkpoint BPB";
            out["files"] = files;
            out["total"] = stats_json(total, false);
            std::ofstream f(json_out);
            if (!f.is_open()) throw std::runtime_error("cannot write " + json_out);
            f << out.dump(1) << "\n";
            std::printf("json written to %s\n", json_out.c_str());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
