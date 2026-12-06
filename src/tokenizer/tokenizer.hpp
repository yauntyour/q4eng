#pragma once
// Header-only BPE tokenizer for Qwen-family tokenizers (tokenizer.json).
//
// The pre-tokenizer reproduces the Qwen split regex exactly:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// followed by GPT-2 byte-level mapping and BPE merges. Merges are applied with
// an id-level priority queue, so long CJK runs stay O(n log n).

#include <array>
#include <cstdint>
#include <fstream>
#include <functional>
#include <queue>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "nlohmann/json.hpp"
#include "unicode.hpp"

class BPETokenizer {
public:
    bool load(const std::string& json_path) {
        std::ifstream f(json_path, std::ios::binary);
        if (!f.is_open()) return false;
        nlohmann::json j;
        try {
            f >> j;
        } catch (...) {
            return false;
        }
        if (!j.contains("model") || !j["model"].is_object() || !j["model"].contains("vocab"))
            return false;
        auto& model = j["model"];
        for (auto it = model["vocab"].begin(); it != model["vocab"].end(); ++it) {
            if (!it.value().is_number_integer()) continue;
            add_token(it.key(), it.value().get<int32_t>());
        }
        if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
            for (auto& at : j["added_tokens"]) {
                if (!at.contains("content") || !at.contains("id")) continue;
                std::string s = at["content"].get<std::string>();
                add_token(s, at["id"].get<int32_t>());
                added_.insert(std::move(s));
            }
        }

        bytelevel_ = false;
        if (j.contains("pre_tokenizer") && j["pre_tokenizer"].is_object())
            bytelevel_ = j["pre_tokenizer"].value("type", "") == "ByteLevel";

        if (model.contains("merges") && model["merges"].is_array()) {
            const auto& merges = model["merges"];
            merge_result_.assign(merges.size(), kNoId);
            pair_rank_.reserve(merges.size() * 2);
            for (size_t i = 0; i < merges.size(); ++i) {
                std::string a, b;
                if (merges[i].is_array() && merges[i].size() == 2) {
                    a = merges[i][0].get<std::string>();
                    b = merges[i][1].get<std::string>();
                } else if (merges[i].is_string()) {
                    const std::string s = merges[i].get<std::string>();
                    size_t sp = s.find(' ');
                    if (sp == std::string::npos) continue;
                    a = s.substr(0, sp);
                    b = s.substr(sp + 1);
                } else {
                    continue;
                }
                int32_t ia = token_id(a), ib = token_id(b), iab = token_id(a + b);
                if (ia < 0 || ib < 0 || iab < 0) continue;
                uint64_t key = ((uint64_t)(uint32_t)ia << 32) | (uint32_t)ib;
                pair_rank_.emplace(key, (int32_t)i);
                merge_result_[i] = iab;
            }
        }

        for (int b = 0; b < 256; ++b) byte_id_[b] = token_id(byte_to_char((uint8_t)b));
        bos_id_ = token_id("<|im_start|>");
        if (bos_id_ < 0) bos_id_ = token_id("<|begin_of_text|>");
        eos_id_ = token_id("<|im_end|>");
        return !id_to_token_.empty();
    }

    std::vector<int32_t> encode(const std::string& text, bool with_special = false) const {
        std::vector<int32_t> ids;
        if (with_special && bos_id_ >= 0) ids.push_back(bos_id_);
        const size_t n = text.size();
        size_t i = 0;
        while (i < n) {
            if (text[i] == '<') {
                size_t close = text.find('>', i + 1);
                if (close != std::string::npos) {
                    auto it = added_.find(text.substr(i, close - i + 1));
                    if (it != added_.end()) {
                        ids.push_back(token_id(*it));
                        i = close + 1;
                        continue;
                    }
                }
            }
            // Only real added tokens split the text; ordinary '<' must stay
            // inside the segment so the pre-tokenizer keeps its boundaries.
            size_t next = next_special_start(text, i + 1);
            if (next == std::string::npos) next = n;
            encode_segment(text.substr(i, next - i), ids);
            i = next;
        }
        if (with_special && eos_id_ >= 0) ids.push_back(eos_id_);
        return ids;
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) {
            if (id < 0 || (size_t)id >= id_to_token_.size()) continue;
            const std::string& tok = id_to_token_[(size_t)id];
            size_t i = 0;
            while (i < tok.size()) {
                size_t adv = 0;
                int cp = utf8_decode(tok.data(), tok.size(), i, adv);
                if (cp < 0) break;
                if (is_byte_level_cp(cp))
                    out.push_back((char)cp_to_byte(cp));
                else
                    out += utf8_encode(cp);
                i += adv;
            }
        }
        return out;
    }

    std::string decode_one(int32_t id) const { return decode(std::vector<int32_t>{id}); }

    int32_t token_id(const std::string& token) const {
        auto it = vocab_.find(token);
        return it == vocab_.end() ? kNoId : it->second;
    }
    size_t vocab_size() const { return id_to_token_.size(); }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }

private:
    static constexpr int32_t kNoId = -1;

    std::unordered_map<std::string, int32_t> vocab_;
    std::unordered_set<std::string> added_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<uint64_t, int32_t> pair_rank_;
    std::vector<int32_t> merge_result_;
    std::array<int32_t, 256> byte_id_{};
    bool bytelevel_ = false;
    int32_t bos_id_ = -1, eos_id_ = -1;

    void add_token(const std::string& s, int32_t id) {
        if (id < 0) return;
        if ((size_t)id >= id_to_token_.size()) id_to_token_.resize((size_t)id + 1);
        id_to_token_[(size_t)id] = s;
        vocab_.emplace(s, id);
    }

    size_t next_special_start(const std::string& text, size_t from) const {
        size_t p = from;
        while (p < text.size()) {
            size_t lt = text.find('<', p);
            if (lt == std::string::npos) return std::string::npos;
            size_t close = text.find('>', lt + 1);
            if (close == std::string::npos) return std::string::npos;
            if (added_.find(text.substr(lt, close - lt + 1)) != added_.end()) return lt;
            p = lt + 1;
        }
        return std::string::npos;
    }

    // ---------------- UTF-8 / byte-level ----------------

    static int utf8_char_len(unsigned char c) {
        if ((c & 0x80) == 0) return 1;
        if ((c & 0xE0) == 0xC0) return 2;
        if ((c & 0xF0) == 0xE0) return 3;
        if ((c & 0xF8) == 0xF0) return 4;
        return 1;
    }

    static int utf8_decode(const char* s, size_t n, size_t p, size_t& adv) {
        if (p >= n) return -1;
        unsigned char c = (unsigned char)s[p];
        int len = utf8_char_len(c);
        if (p + (size_t)len > n) {
            adv = 1;
            return c;
        }
        int cp;
        if (len == 1) {
            cp = c;
        } else if (len == 2) {
            cp = ((c & 0x1F) << 6) | ((unsigned char)s[p + 1] & 0x3F);
        } else if (len == 3) {
            cp = ((c & 0x0F) << 12) | (((unsigned char)s[p + 1] & 0x3F) << 6) |
                 ((unsigned char)s[p + 2] & 0x3F);
        } else {
            cp = ((c & 0x07) << 18) | (((unsigned char)s[p + 1] & 0x3F) << 12) |
                 (((unsigned char)s[p + 2] & 0x3F) << 6) | ((unsigned char)s[p + 3] & 0x3F);
        }
        adv = (size_t)len;
        return cp;
    }

    static std::string utf8_encode(int cp) {
        std::string s;
        if (cp < 0x80) {
            s += (char)cp;
        } else if (cp < 0x800) {
            s += (char)(0xC0 | (cp >> 6));
            s += (char)(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            s += (char)(0xE0 | (cp >> 12));
            s += (char)(0x80 | ((cp >> 6) & 0x3F));
            s += (char)(0x80 | (cp & 0x3F));
        } else {
            s += (char)(0xF0 | (cp >> 18));
            s += (char)(0x80 | ((cp >> 12) & 0x3F));
            s += (char)(0x80 | ((cp >> 6) & 0x3F));
            s += (char)(0x80 | (cp & 0x3F));
        }
        return s;
    }

    static constexpr int BL_UNMAPPED = 256;

    static const std::array<uint16_t, 324>& byte_table() {
        static const std::array<uint16_t, 324> tbl = [] {
            std::array<uint16_t, 324> t;
            t.fill((uint16_t)BL_UNMAPPED);
            for (int b = 33; b <= 126; b++) t[b] = (uint16_t)b;
            for (int b = 161; b <= 172; b++) t[b] = (uint16_t)b;
            for (int b = 174; b <= 255; b++) t[b] = (uint16_t)b;
            int n = 0;
            for (int b = 0; b < 256; b++)
                if (t[b] == BL_UNMAPPED) t[256 + n++] = (uint16_t)b;
            return t;
        }();
        return tbl;
    }

    static int byte_to_cp(uint8_t b) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255))
            return b;
        int n = 0;
        for (int x = 0; x < b; x++)
            if (!((x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255)))
                n++;
        return 256 + n;
    }

    static bool is_byte_level_cp(int cp) {
        return cp >= 0 && cp <= 323 && byte_table()[(size_t)cp] != BL_UNMAPPED;
    }

    static uint8_t cp_to_byte(int cp) { return (uint8_t)byte_table()[(size_t)cp]; }

    static std::string byte_to_char(uint8_t b) { return utf8_encode(byte_to_cp(b)); }

    // ---------------- BPE over one pre-token ----------------

    void bpe_word(const char* w, size_t n, std::vector<int32_t>& out) const {
        if (n == 0) return;
        std::vector<int32_t> sym(n);
        size_t m = 0;
        for (size_t i = 0; i < n; ++i) {
            int32_t id = byte_id_[(unsigned char)w[i]];
            if (id >= 0) sym[m++] = id;
        }
        sym.resize(m);
        if (m <= 1) {
            out.insert(out.end(), sym.begin(), sym.end());
            return;
        }
        std::vector<int32_t> prev(m), next(m);
        std::vector<char> alive(m, 1);
        for (size_t i = 0; i < m; ++i) {
            prev[i] = i ? (int32_t)i - 1 : -1;
            next[i] = (i + 1 < m) ? (int32_t)i + 1 : -1;
        }
        using Item = std::tuple<int32_t, int32_t, int32_t>;  // rank, left, right
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
        auto rank_of = [&](int32_t a, int32_t b) -> int32_t {
            auto it = pair_rank_.find(((uint64_t)(uint32_t)a << 32) | (uint32_t)b);
            return it == pair_rank_.end() ? kNoId : it->second;
        };
        auto push_pair = [&](int32_t li) {
            int32_t ri = next[(size_t)li];
            if (ri < 0) return;
            int32_t r = rank_of(sym[(size_t)li], sym[(size_t)ri]);
            if (r >= 0) pq.emplace(r, li, ri);
        };
        for (size_t i = 0; i + 1 < m; ++i) push_pair((int32_t)i);
        while (!pq.empty()) {
            auto [r, li, ri] = pq.top();
            pq.pop();
            if (!alive[(size_t)li] || !alive[(size_t)ri]) continue;
            if (next[(size_t)li] != ri) continue;
            if (rank_of(sym[(size_t)li], sym[(size_t)ri]) != r) continue;
            if (r >= (int32_t)merge_result_.size()) continue;
            int32_t merged = merge_result_[(size_t)r];
            if (merged < 0) continue;
            sym[(size_t)li] = merged;
            alive[(size_t)ri] = 0;
            next[(size_t)li] = next[(size_t)ri];
            if (next[(size_t)ri] >= 0) prev[(size_t)next[(size_t)ri]] = li;
            if (prev[(size_t)li] >= 0) push_pair(prev[(size_t)li]);
            push_pair(li);
        }
        for (int32_t li = 0; li >= 0; li = next[(size_t)li]) out.push_back(sym[(size_t)li]);
    }

    // ---------------- pre-tokenizers ----------------

    using Range = std::pair<size_t, size_t>;

    void encode_segment(const std::string& seg, std::vector<int32_t>& ids) const {
        std::vector<Range> words;
        words.reserve(seg.size() / 2 + 1);
        if (bytelevel_)
            pretokenize_bytelevel(seg, words);
        else
            pretokenize_qwen(seg, words);
        for (auto& w : words) bpe_word(seg.data() + w.first, w.second - w.first, ids);
    }

    static size_t prev_char_start(const std::string& t, size_t p, size_t floor) {
        size_t q = p;
        while (q > floor && (((unsigned char)t[q - 1] & 0xC0) == 0x80)) --q;
        return q > floor ? q - 1 : floor;
    }

    // Faithful matcher for the Qwen split regex (ordered alternatives).
    void pretokenize_qwen(const std::string& t, std::vector<Range>& out) const {
        const size_t n = t.size();
        auto cp_at = [&](size_t p, size_t& adv) -> int {
            return utf8_decode(t.data(), n, p, adv);
        };
        auto push = [&](size_t b, size_t e) {
            if (e > b) out.emplace_back(b, e);
        };
        auto is_lm = [](int cp) { return unicode_tbl::is_letter_mark(cp); };
        auto is_num = [](int cp) { return unicode_tbl::is_number(cp); };
        auto is_ws = [](int cp) { return unicode_tbl::is_whitespace(cp); };
        auto is_punct = [](int cp) {
            return !unicode_tbl::is_whitespace(cp) && !unicode_tbl::is_letter_mark(cp) &&
                   !unicode_tbl::is_number(cp);
        };
        auto ascii_lower = [](char c) -> char {
            return (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c;
        };
        auto consume = [&](size_t p, auto pred) -> size_t {
            size_t adv;
            while (p < n) {
                int cp = cp_at(p, adv);
                if (!pred(cp)) break;
                p += adv;
            }
            return p;
        };

        size_t i = 0;
        while (i < n) {
            size_t adv;
            int cp = cp_at(i, adv);

            // (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (cp == '\'' && i + 2 <= n) {
                char c1 = ascii_lower(t[i + 1]);
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    push(i, i + 2);
                    i += 2;
                    continue;
                }
                if (i + 3 <= n) {
                    char c2 = ascii_lower(t[i + 2]);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
                        (c1 == 'l' && c2 == 'l')) {
                        push(i, i + 3);
                        i += 3;
                        continue;
                    }
                }
            }

            // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if (is_lm(cp)) {
                size_t j = consume(i, is_lm);
                push(i, j);
                i = j;
                continue;
            }
            if (cp != '\r' && cp != '\n' && !is_num(cp)) {
                size_t j = i + adv;
                if (j < n) {
                    size_t adv2;
                    int cp2 = cp_at(j, adv2);
                    if (is_lm(cp2)) {
                        size_t k = consume(j, is_lm);
                        push(i, k);
                        i = k;
                        continue;
                    }
                }
            }

            // \p{N}
            if (is_num(cp)) {
                push(i, i + adv);
                i += adv;
                continue;
            }

            //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            auto punct_tail = [&](size_t p) {
                size_t k = consume(p, is_punct);
                while (k < n) {
                    size_t a2;
                    int c2 = cp_at(k, a2);
                    if (c2 != '\r' && c2 != '\n') break;
                    k += a2;
                }
                return k;
            };
            if (cp == ' ') {
                size_t j = i + adv;
                if (j < n) {
                    size_t adv2;
                    int cp2 = cp_at(j, adv2);
                    if (is_punct(cp2)) {
                        size_t k = punct_tail(j);
                        push(i, k);
                        i = k;
                        continue;
                    }
                }
            }
            if (is_punct(cp)) {
                size_t k = punct_tail(i);
                push(i, k);
                i = k;
                continue;
            }

            // \s*[\r\n]+ and \s+(?!\S)|\s+
            if (is_ws(cp)) {
                size_t j = i, last_nl_end = i;
                bool has_nl = false;
                while (j < n) {
                    size_t a2;
                    int c2 = cp_at(j, a2);
                    if (!is_ws(c2)) break;
                    if (c2 == '\r' || c2 == '\n') {
                        has_nl = true;
                        last_nl_end = j + a2;
                    }
                    j += a2;
                }
                if (has_nl) {
                    push(i, last_nl_end);
                    i = last_nl_end;
                    continue;
                }
                size_t last = prev_char_start(t, j, i);
                if (j < n && last > i) {
                    push(i, last);
                    i = last;
                } else {
                    push(i, j);
                    i = j;
                }
                continue;
            }

            push(i, i + adv);  // unreachable for valid input
            i += adv;
        }
    }

    // GPT-2 style pre-tokenizer:
    // 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
    void pretokenize_bytelevel(const std::string& t, std::vector<Range>& out) const {
        const size_t n = t.size();
        auto cp_at = [&](size_t p, size_t& adv) -> int {
            return utf8_decode(t.data(), n, p, adv);
        };
        auto push = [&](size_t b, size_t e) {
            if (e > b) out.emplace_back(b, e);
        };
        auto is_letter = [](int cp) { return unicode_tbl::is_letter_mark(cp); };
        auto is_digit = [](int cp) { return unicode_tbl::is_number(cp); };
        auto is_ws = [](int cp) { return unicode_tbl::is_whitespace(cp); };
        auto is_other = [](int cp) {
            return !unicode_tbl::is_whitespace(cp) && !unicode_tbl::is_letter_mark(cp) &&
                   !unicode_tbl::is_number(cp);
        };
        auto consume = [&](size_t p, auto pred) -> size_t {
            size_t adv;
            while (p < n) {
                int cp = cp_at(p, adv);
                if (!pred(cp)) break;
                p += adv;
            }
            return p;
        };

        size_t i = 0;
        while (i < n) {
            size_t adv;
            int cp = cp_at(i, adv);

            if (cp == '\'' && i + 2 <= n) {
                char c1 = t[i + 1];
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    push(i, i + 2);
                    i += 2;
                    continue;
                }
                if (i + 3 <= n) {
                    char c2 = t[i + 2];
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
                        (c1 == 'l' && c2 == 'l')) {
                        push(i, i + 3);
                        i += 3;
                        continue;
                    }
                }
            }

            if (cp == ' ') {
                size_t j = i + adv;
                if (j < n) {
                    size_t adv2;
                    int cp2 = cp_at(j, adv2);
                    if (is_letter(cp2)) {
                        size_t k = consume(j, is_letter);
                        push(i, k);
                        i = k;
                        continue;
                    }
                    if (is_digit(cp2)) {
                        size_t k = consume(j, is_digit);
                        push(i, k);
                        i = k;
                        continue;
                    }
                    if (is_other(cp2)) {
                        size_t k = consume(j, is_other);
                        push(i, k);
                        i = k;
                        continue;
                    }
                }
            }

            if (is_letter(cp)) {
                size_t k = consume(i, is_letter);
                push(i, k);
                i = k;
                continue;
            }
            if (is_digit(cp)) {
                size_t k = consume(i, is_digit);
                push(i, k);
                i = k;
                continue;
            }
            if (is_other(cp)) {
                size_t k = consume(i, is_other);
                push(i, k);
                i = k;
                continue;
            }

            if (is_ws(cp)) {
                size_t j = consume(i, is_ws);
                size_t last = prev_char_start(t, j, i);
                if (j < n && last > i) {
                    push(i, last);
                    i = last;
                } else {
                    push(i, j);
                    i = j;
                }
                continue;
            }

            push(i, i + adv);
            i += adv;
        }
    }
};
