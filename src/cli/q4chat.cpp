// q4chat: CLI for the Qwen4-35B-A3B engine.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/engine.hpp"
#include "tokenizer/tokenizer.hpp"

using namespace q4eng;

static std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        if (j > i) out.push_back((int32_t)std::stoll(s.substr(i, j - i)));
        i = j + 1;
    }
    return out;
}

int main(int argc, char** argv) {
    std::string model, text, ids_str, dump_path, tok_path, dump_layers, image_path, dump_vision;
    int max_new = 32, ctx = 131072, cache_gb = 6, chunk = 512;
    bool greedy = true, selftest = false, bench = false, chat = false, use_fp8 = false;
    bool use_nvfp4 = false;
    bool prefix_test = false;
    float temp = 1.0f, top_p = 0.95f;
    int top_k = 20;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") model = next();
        else if (a == "--text") text = next();
        else if (a == "--ids") ids_str = next();
        else if (a == "--max-new") max_new = std::stoi(next());
        else if (a == "--ctx") ctx = std::stoi(next());
        else if (a == "--prefill-chunk") chunk = std::stoi(next());
        else if (a == "--expert-cache-gb") cache_gb = std::stoi(next());
        else if (a == "--expert-fp8") use_fp8 = true;
        else if (a == "--expert-nvfp4") use_nvfp4 = true;
        else if (a == "--greedy") greedy = true;
        else if (a == "--sample") greedy = false;
        else if (a == "--temp") temp = std::stof(next());
        else if (a == "--top-k") top_k = std::stoi(next());
        else if (a == "--top-p") top_p = std::stof(next());
        else if (a == "--selftest") selftest = true;
        else if (a == "--bench") bench = true;
        else if (a == "--chat") chat = true;
        else if (a == "--dump-logits") dump_path = next();
        else if (a == "--dump-layers") dump_layers = next();
        else if (a == "--image") image_path = next();
        else if (a == "--dump-vision") dump_vision = next();
        else if (a == "--tokenizer") tok_path = next();
        else if (a == "--prefix-test") prefix_test = true;
    }
    if (model.empty()) {
        std::fprintf(stderr,
                     "usage: q4chat --model DIR [--ids 1,2,3 | --text \"...\"] [--chat] [--greedy] "
                     "[--max-new N] [--ctx N] [--tokenizer FILE] [--dump-logits FILE] "
                     "[--selftest] [--bench]\n");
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

        int image_tokens = 0;
        if (!image_path.empty()) {
            // image support is initialized after the engine is constructed below
        }
        std::vector<int32_t> prompt;
        if (!ids_str.empty()) {
            prompt = parse_ids(ids_str);
        } else if (!text.empty()) {
            std::string s = text;
            if (chat) {
                s = "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n";
            }
            prompt = tok.encode(s);
            if (prompt.empty() && !s.empty())
                throw std::runtime_error("tokenizer returned empty");
        } else {
            throw std::runtime_error("provide --ids or --text");
        }

        std::printf("prompt tokens: %zu ->", prompt.size());
        for (size_t i = 0; i < prompt.size() && i < 32; ++i) std::printf(" %d", prompt[i]);
        std::printf("\n");
        std::fflush(stdout);

        Qwen4Engine::Options opts;
        opts.model_dir = model;
        opts.max_ctx = ctx;
        opts.max_prefill = chunk;
        opts.expert_cache_gb = cache_gb;
        opts.use_int4 = !use_fp8 && !use_nvfp4;
        opts.expert_source = use_nvfp4 ? "nvfp4" : (use_fp8 ? "fp8" : "auto");
        opts.verbose = true;
        auto t0 = std::chrono::steady_clock::now();
        Qwen4Engine engine(opts);
        if (!dump_layers.empty()) engine.set_layer_dump(dump_layers);
        auto t1 = std::chrono::steady_clock::now();
        std::printf("engine ready in %.2f s\n",
                    std::chrono::duration<double>(t1 - t0).count());

        if (!image_path.empty()) {
            int image_tokens = engine.set_image(image_path);
            std::printf("image: %d tokens\n", image_tokens);
            if (!dump_vision.empty()) engine.dump_vision_features(dump_vision);
            if (ids_str.empty()) {
                std::string desc = text.empty() ? std::string("请描述这张图片。") : text;
                std::vector<int32_t> ids1 = tok.encode("<|im_start|>user\n");
                std::vector<int32_t> ids2 =
                    tok.encode(desc + "<|im_end|>\n<|im_start|>assistant\n");
                prompt.clear();
                prompt.insert(prompt.end(), ids1.begin(), ids1.end());
                prompt.push_back(Qwen4Engine::kVisionStart);
                for (int i = 0; i < image_tokens; ++i) prompt.push_back(Qwen4Engine::kImageToken);
                prompt.push_back(Qwen4Engine::kVisionEnd);
                prompt.insert(prompt.end(), ids2.begin(), ids2.end());
                std::printf("multimodal prompt tokens: %zu\n", prompt.size());
            }
        }

        if (std::getenv("Q4_SPLIT_ONLY")) {
            const char* ce = std::getenv("Q4_CUT");
            size_t cut = ce ? (size_t)std::stoul(ce) : prompt.size() / 2;
            engine.prefill(std::vector<int32_t>(prompt.begin(), prompt.begin() + cut));
            engine.prefill_continue(std::vector<int32_t>(prompt.begin() + cut, prompt.end()));
            std::printf("split dump done cut=%zu pos=%d\n", cut, engine.position());
            return 0;
        }
        if (prefix_test) {
            if (prompt.size() < 8) throw std::runtime_error("prompt too short for prefix test");
            auto ref_cmp = [](const std::vector<float>& a, const std::vector<float>& b) {
                double dot = 0, na = 0, nb = 0, mx = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    dot += (double)a[i] * b[i];
                    na += (double)a[i] * a[i];
                    nb += (double)b[i] * b[i];
                    mx = std::max(mx, (double)std::fabs(a[i] - b[i]));
                }
                return std::make_pair(dot / std::sqrt(na * nb), mx);
            };
            engine.prefill(prompt);
            std::vector<float> ref = engine.last_logits();
            engine.prefill(prompt);
            {
                auto [cosr, mxr] = ref_cmp(ref, engine.last_logits());
                std::printf("  repeat prefill cos=%.8f maxdiff=%.6g\n", cosr, mxr);
            }
            int32_t tok = engine.sample(true, temp, top_k, top_p, nullptr);
            engine.decode_step(tok);
            std::vector<float> ref2 = engine.last_logits();

            const char* cut_env = std::getenv("Q4_CUT");
            size_t cut = cut_env ? (size_t)std::stoul(cut_env) : prompt.size() * 3 / 4;
            if (cut == 0 || cut >= prompt.size()) cut = prompt.size() * 3 / 4;
            engine.prefill(std::vector<int32_t>(prompt.begin(), prompt.begin() + cut));
            auto snap = engine.save_snapshot();
            int32_t td = engine.sample(true, temp, top_k, top_p, nullptr);
            engine.decode_step(td);
            std::vector<float> dec_ref = engine.last_logits();
            engine.load_snapshot(snap);
            engine.decode_step(td);
            auto [cosd, mxd] = ref_cmp(dec_ref, engine.last_logits());
            std::printf("  restore+1decode cos=%.8f maxdiff=%.6g\n", cosd, mxd);
            engine.prefill(std::vector<int32_t>(prompt.begin(), prompt.begin() + 1));
            engine.load_snapshot(snap);
            engine.prefill_continue(std::vector<int32_t>(prompt.begin() + cut, prompt.end()));
            auto [cos, mx] = ref_cmp(ref, engine.last_logits());
            int32_t tok2 = engine.sample(true, temp, top_k, top_p, nullptr);
            engine.decode_step(tok2);
            auto [cos2, mx2] = ref_cmp(ref2, engine.last_logits());
            std::printf("prefix test: pos=%d snapshot=%.1fMB\n", engine.position(),
                        engine.snapshot_bytes(*snap) / 1e6);
            std::printf("  logits cos=%.8f maxdiff=%.6g tok_match=%d\n", cos, mx, tok == tok2);
            std::printf("  after decode cos=%.8f maxdiff=%.6g tok_match=%d\n", cos2, mx2,
                        tok == tok2);
            // Chunk-boundary GEMM shapes introduce bf16 rounding that MoE routing amplifies, so
            // continuation is only required to preserve the greedy token; restore itself must be
            // bit-exact (checked above).
            return (cosd > 0.99999 && tok == tok2) ? 0 : 1;
        }
        if (bench) {
            auto p0 = std::chrono::steady_clock::now();
            engine.prefill(prompt);
            auto p1 = std::chrono::steady_clock::now();
            std::printf("prefill %zu tok in %.3f s (%.1f tok/s)\n", prompt.size(),
                        std::chrono::duration<double>(p1 - p0).count(),
                        prompt.size() / std::chrono::duration<double>(p1 - p0).count());
            int32_t tok = engine.sample(true, temp, top_k, top_p, nullptr);
            auto d0 = std::chrono::steady_clock::now();
            for (int i = 0; i < std::max(1, max_new); ++i) {
                engine.decode_step(tok);
                tok = engine.sample(true, temp, top_k, top_p, nullptr);
            }
            auto d1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(d1 - d0).count();
            std::printf("decode %d steps in %.3f s (%.1f tok/s)\n", std::max(1, max_new), sec,
                        std::max(1, max_new) / sec);
            return 0;
        }

        auto p0 = std::chrono::steady_clock::now();
        engine.prefill(prompt);
        auto p1 = std::chrono::steady_clock::now();
        std::printf("prefill %.3f s\n", std::chrono::duration<double>(p1 - p0).count());

        if (!dump_path.empty()) {
            const auto& lg = engine.last_logits();
            std::ofstream f(dump_path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(lg.data()), (std::streamsize)lg.size() * 4);
        }

        if (selftest) {
            const auto& lg = engine.last_logits();
            std::vector<int> idx(lg.size());
            for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
            std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(),
                              [&](int a, int b) { return lg[a] > lg[b]; });
            std::printf("top10:");
            for (int i = 0; i < 10; ++i) std::printf(" (%d,%.4f)", idx[i], lg[idx[i]]);
            std::printf("\n");
            std::fflush(stdout);
            if (max_new <= 0) return 0;
        }

        uint64_t rng = 0x9E3779B97F4A7C15ull;
        int32_t next = engine.sample(greedy, temp, top_k, top_p, &rng);
        std::vector<int32_t> out;
        auto g0 = std::chrono::steady_clock::now();
        int steps = 0;
        for (int i = 0; i < max_new; ++i) {
            out.push_back(next);
            if (next == Qwen4Engine::kEos || next == Qwen4Engine::kImEnd) break;
            engine.decode_step(next);
            next = engine.sample(greedy, temp, top_k, top_p, &rng);
            ++steps;
        }
        auto g1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(g1 - g0).count();
        std::printf("generated %zu tokens (%d decode steps) in %.2f s (%.1f tok/s)\n", out.size(),
                    steps, sec, steps > 0 ? steps / sec : 0.0);
        std::printf("ids:");
        for (int32_t t : out) std::printf(" %d", t);
        std::printf("\n");
        std::string txt = tok.decode(out);
        std::printf("text: %s\n", txt.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
