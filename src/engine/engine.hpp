#pragma once
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4eng {

// Thrown when the prompt/generation would exceed the configured context window.
class ContextLengthError : public std::runtime_error {
public:
    explicit ContextLengthError(const std::string& msg) : std::runtime_error(msg) {}
};

class Qwen4Engine {
public:
    struct Options {
        std::string model_dir;
        int max_ctx = 4096;      // decode KV capacity
        int max_prefill = 512;   // dense-attention prefill cap (M2)
        int expert_cache_gb = 6;    // VRAM LRU cache for routed experts
        int max_image_pixels = 1048576;  // smart-resize cap for vision input
        bool use_int4 = true;       // prefer the int4 derived expert cache when present
        std::string expert_source = "auto";  // "auto" (int4) | "fp8" (quality-first)
        bool verbose = false;
    };

    explicit Qwen4Engine(const Options& opts);
    ~Qwen4Engine();

    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    int vocab() const;

    // Load + encode one image, returns the number of image tokens (placeholders) it occupies.
    int set_image(const std::string& path);

    // Reset KV cache / recurrent state, then process the prompt (stores logits of the last token).
    void prefill(const std::vector<int32_t>& ids);
    // Process more prompt tokens without resetting the current context (for KV prefix reuse).
    // Continuation is text-only: prompts containing image tokens must start from prefill().
    void prefill_continue(const std::vector<int32_t>& ids);
    // Process one token at the current position; stores logits for it.
    void decode_step(int32_t token);

    // Teacher-forced scoring for evaluation (q4eval): process ids — score_chunk resets
    // the context first, score_continue appends — and return per-position NLL
    // = -ln p(next_ids[j] | prefix through ids[j]). Both vectors must have the same
    // length; text tokens only. Uses the prefill (W8A8) numerics, not decode GEMV.
    std::vector<float> score_chunk(const std::vector<int32_t>& ids,
                                   const std::vector<int32_t>& next_ids);
    std::vector<float> score_continue(const std::vector<int32_t>& ids,
                                      const std::vector<int32_t>& next_ids);
    // Number of tokens processed so far.
    int position() const;

    // Full-context snapshot (KV + recurrent/conv states + position/history) held in pinned host
    // memory. Snapshots are immutable and can be restored later to skip a shared prefix.
    struct ContextSnapshot;
    std::shared_ptr<ContextSnapshot> save_snapshot();
    void load_snapshot(const std::shared_ptr<ContextSnapshot>& snap);
    size_t snapshot_bytes(const ContextSnapshot& snap) const;

    // Sample from the last logits.
    int32_t sample(bool greedy, float temperature, int top_k, float top_p, uint64_t* rng) const;
    const std::vector<float>& last_logits() const;

    // Debug: write per-layer hidden states as raw float32 (S x 8192) into dir.
    void set_layer_dump(const std::string& dir);
    // Debug: write merged vision features (img_tokens x 2048) as raw float32.
    void dump_vision_features(const std::string& path) const;

    // Chat template helper (Qwen ChatML style, no tools).
    static std::vector<int32_t> apply_chat_prefix_ids(const std::vector<int32_t>& user_ids,
                                                      const std::vector<int32_t>& im_start,
                                                      const std::vector<int32_t>& im_end,
                                                      const std::vector<int32_t>& assistant_ids);
    static constexpr int32_t kImStart = 248045;
    static constexpr int32_t kImEnd = 248046;
    static constexpr int32_t kEos = 248044;
    static constexpr int32_t kVisionStart = 248053;
    static constexpr int32_t kVisionEnd = 248054;
    static constexpr int32_t kImageToken = 248056;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4eng
