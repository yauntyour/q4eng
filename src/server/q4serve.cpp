// q4serve: OpenAI-compatible Chat Completions server for the Qwen4 engine.
// Built on servic.cpp (Boost.Asio coroutines). HTTP is concurrent; generation is
// serialized through one worker (single GPU / single KV state).
// Agent-client compatible: tools/tool_calls, SSE with reasoning_content deltas,
// usage chunks and [DONE].
#define NOMINMAX
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "engine/engine.hpp"
#include "nlohmann/json.hpp"
#include "servic.hpp"

using json = nlohmann::json;
namespace fs = std::filesystem;
using namespace q4eng;

namespace {

int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string b64_decode(const std::string& in) {
    auto val = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::string out;
    int acc = 0, bits = 0;
    for (unsigned char c : in) {
        int d = val(c);
        if (d < 0) continue;
        acc = (acc << 6) | d;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

std::string trim_copy(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

void trim_partial_utf8(std::string& s) {
    if (s.empty()) return;
    size_t i = s.size();
    size_t back = 0;
    while (i > 0 && back < 4) {
        --i;
        ++back;
        unsigned char c = (unsigned char)s[i];
        if ((c & 0xC0) != 0x80) {
            size_t need = (c < 0x80) ? 1 : (c < 0xE0) ? 2 : (c < 0xF0) ? 3 : 4;
            if (back < need) s.resize(i);
            return;
        }
    }
}

// The tokenizer decodes a token-list whose tail splits a multi-byte character as
// U+FFFD. Hold that tail back: once the character completes, the decoded text
// no longer starts with the emitted prefix (the replacement char is gone), so the
// monotone-delta check would drop every later token and the stream would stall.
std::string hold_partial_output(std::string s) {
    trim_partial_utf8(s);
    static const std::string kRepl = "\xEF\xBF\xBD";
    while (s.size() >= kRepl.size() && s.compare(s.size() - kRepl.size(), kRepl.size(), kRepl) == 0)
        s.resize(s.size() - kRepl.size());
    return s;
}

std::string hold_tool_prefix(std::string s, const std::string& tag) {
    size_t maxk = std::min(s.size(), tag.size() - 1);
    for (size_t k = maxk; k > 0; --k) {
        if (s.compare(s.size() - k, k, tag, 0, k) == 0) {
            s.resize(s.size() - k);
            break;
        }
    }
    return s;
}

// ---------------- persistent tokenizer daemon ----------------
class Tokd {
public:
    ~Tokd() {
        if (stdin_w_) CloseHandle(stdin_w_);
        if (stdout_r_) CloseHandle(stdout_r_);
        if (pi_.hProcess) {
            TerminateProcess(pi_.hProcess, 0);
            CloseHandle(pi_.hThread);
            CloseHandle(pi_.hProcess);
        }
    }

    bool start(const std::string& python, const std::string& script, const std::string& model_dir) {
        SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
        HANDLE stdin_r = nullptr, stdout_w = nullptr;
        if (!CreatePipe(&stdin_r, &stdin_w_, &sa, 0)) return false;
        if (!CreatePipe(&stdout_r_, &stdout_w, &sa, 0)) return false;
        SetHandleInformation(stdin_w_, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(stdout_r_, HANDLE_FLAG_INHERIT, 0);
        std::string cmd = "\"" + python + "\" -u \"" + script + "\" \"" + model_dir + "\"";
        STARTUPINFOA si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = stdin_r;
        si.hStdOutput = stdout_w;
        si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
        BOOL ok = CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                                 nullptr, nullptr, &si, &pi_);
        CloseHandle(stdin_r);
        CloseHandle(stdout_w);
        if (!ok) return false;
        json r = call(json{{"op", "ping"}});
        return r.value("pong", false);
    }

    json call(const json& req) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string line = req.dump();
        line.push_back('\n');
        DWORD wrote = 0;
        if (!WriteFile(stdin_w_, line.data(), (DWORD)line.size(), &wrote, nullptr) ||
            wrote != line.size())
            return {{"error", "tokd write failed"}};
        std::string resp;
        if (!read_line(resp)) return {{"error", "tokd read failed"}};
        try {
            return json::parse(resp);
        } catch (...) {
            return {{"error", "tokd bad json"}};
        }
    }

private:
    bool read_line(std::string& out) {
        for (;;) {
            auto pos = buf_.find('\n');
            if (pos != std::string::npos) {
                out = buf_.substr(0, pos);
                buf_.erase(0, pos + 1);
                return true;
            }
            char tmp[4096];
            DWORD got = 0;
            if (!ReadFile(stdout_r_, tmp, sizeof(tmp), &got, nullptr) || got == 0) return false;
            buf_.append(tmp, got);
        }
    }

    HANDLE stdin_w_ = nullptr, stdout_r_ = nullptr;
    PROCESS_INFORMATION pi_{};
    std::mutex mu_;
    std::string buf_;
};

// ---------------- request job ----------------
struct Job {
    std::string id;
    json req;
    bool stream = false;
    std::mutex m;
    std::condition_variable cv;
    std::deque<json> deltas;
    json tool_calls = json::array();
    bool finished = false;
    std::atomic<bool> cancelled{false};
    std::string error;
    std::string error_code;
    std::string finish_reason;
    std::string content;
    std::string reasoning;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int reuse_tokens = 0;
    int max_new = 0;
    std::string effort;
    int64_t created = 0;
    std::string model;
    int64_t t_start_us = 0;
    double prep_ms = 0, prefill_ms = 0, decode_ms = 0, ttft_ms = -1;
    double prefill_tok_s = 0, decode_tok_s = 0;
    bool first_delta = false;
};

struct ServerState {
    Qwen4Engine* engine = nullptr;
    Tokd* tokd = nullptr;
    std::string model_id = "qwen4-35b-a3b";
    std::string api_key;
    int default_max_new = 4096;
    size_t max_queue = 64;
    std::deque<std::shared_ptr<Job>> queue;
    std::mutex qm;
    std::condition_variable qcv;
    std::atomic<long long> requests{0}, completed{0}, cancelled{0}, tokens{0};
    std::atomic<long long> pref_tokens{0}, dec_tokens{0}, pref_us{0}, dec_us{0};
    std::atomic<long long> prefix_hits{0}, prefix_tokens{0};
    std::atomic<int> active{0};
    std::atomic<bool> stopping{false};
    int64_t started_at = now_ms();
    std::ofstream eventlog;
    std::mutex logm;
    std::atomic<long long> seq{0};
};

ServerState g;

// Immutable full-context snapshots keyed by an exact token prefix.
// Front of the list is the coldest entry. `pinned` entries (the stable
// system+tools head) are only evicted after every unpinned snapshot.
struct PrefixEntry {
    std::vector<int32_t> ids;
    std::shared_ptr<Qwen4Engine::ContextSnapshot> snap;
    size_t bytes = 0;
    bool pinned = false;
    std::chrono::steady_clock::time_point last_used;
};
static std::list<PrefixEntry> g_prefixes;
static std::atomic<size_t> g_prefix_bytes{0};
static size_t g_prefix_budget = 0;
static size_t g_prefix_pin_cap = 0;
static int g_prefix_ttl_sec = 900;
static std::mutex g_pm;
static std::condition_variable g_pcv;

// KV is 20KB/token (10 full layers, BF16), plus 63MB GDN state, 3MB conv state, ~1MB logits.
static size_t prefix_estimate_bytes(size_t tokens) {
    return tokens * 20480 + 67 * 1024 * 1024;
}

// Default cap: one snapshot of the largest allowed context plus an eighth of
// that size, so the pinned head and a full-length conversation snapshot can
// coexist instead of evicting each other.
static size_t prefix_default_budget(int ctx_tokens) {
    size_t full = prefix_estimate_bytes((size_t)std::max(1, ctx_tokens));
    return full + full / 8;
}

// Caller must hold g_pm.
static void prefix_purge_locked(std::chrono::steady_clock::time_point now) {
    if (g_prefix_ttl_sec <= 0) return;
    size_t freed = 0;
    for (auto it = g_prefixes.begin(); it != g_prefixes.end();) {
        auto idle = std::chrono::duration_cast<std::chrono::seconds>(now - it->last_used);
        if (idle.count() >= g_prefix_ttl_sec) {
            freed += it->bytes;
            it = g_prefixes.erase(it);
        } else {
            ++it;
        }
    }
    if (freed) g_prefix_bytes.fetch_sub(freed);
}

static void prefix_clear() {
    std::lock_guard<std::mutex> lk(g_pm);
    g_prefixes.clear();
    g_prefix_bytes.store(0);
}

static size_t prefix_entries() {
    std::lock_guard<std::mutex> lk(g_pm);
    return g_prefixes.size();
}

static std::shared_ptr<Qwen4Engine::ContextSnapshot> prefix_lookup(const std::vector<int32_t>& ids,
                                                                   size_t& matched) {
    matched = 0;
    std::lock_guard<std::mutex> lk(g_pm);
    prefix_purge_locked(std::chrono::steady_clock::now());
    auto best = g_prefixes.end();
    for (auto it = g_prefixes.begin(); it != g_prefixes.end(); ++it) {
        if (it->ids.empty() || it->ids.size() > ids.size()) continue;
        if (best != g_prefixes.end() && it->ids.size() <= best->ids.size()) continue;
        if (std::equal(it->ids.begin(), it->ids.end(), ids.begin())) best = it;
    }
    if (best == g_prefixes.end()) return nullptr;
    matched = best->ids.size();
    best->last_used = std::chrono::steady_clock::now();
    g_prefixes.splice(g_prefixes.end(), g_prefixes, best);
    return best->snap;  // shared_ptr keeps the snapshot alive after unlock
}

static void prefix_store(std::vector<int32_t> ids,
                         std::shared_ptr<Qwen4Engine::ContextSnapshot> snap, bool pinned) {
    if (!g_prefix_budget || !g.engine || !snap || ids.empty()) return;
    size_t bytes = g.engine->snapshot_bytes(*snap);
    if (bytes > g_prefix_budget) {
        std::fprintf(stderr, "[serve] prefix snapshot %zuMB > cache budget %zuMB, not cached\n",
                     bytes >> 20, g_prefix_budget >> 20);
        return;
    }
    if (pinned && bytes > g_prefix_pin_cap) pinned = false;
    std::lock_guard<std::mutex> lk(g_pm);
    auto now = std::chrono::steady_clock::now();
    prefix_purge_locked(now);
    size_t used = g_prefix_bytes.load();
    for (auto it = g_prefixes.begin(); it != g_prefixes.end();) {
        if (it->ids == ids) {
            used -= it->bytes;
            it = g_prefixes.erase(it);
        } else {
            ++it;
        }
    }
    if (pinned) {
        size_t pinned_used = 0;
        for (auto& e : g_prefixes)
            if (e.pinned) pinned_used += e.bytes;
        while (pinned_used + bytes > g_prefix_pin_cap) {
            auto victim = g_prefixes.end();
            for (auto it = g_prefixes.begin(); it != g_prefixes.end(); ++it)
                if (it->pinned) {
                    victim = it;
                    break;
                }
            if (victim == g_prefixes.end()) break;
            pinned_used -= victim->bytes;
            used -= victim->bytes;
            g_prefixes.erase(victim);
        }
    }
    while (used + bytes > g_prefix_budget && !g_prefixes.empty()) {
        auto victim = g_prefixes.end();
        for (auto it = g_prefixes.begin(); it != g_prefixes.end(); ++it)
            if (!it->pinned) {
                victim = it;
                break;
            }
        if (victim == g_prefixes.end()) {
            if (!pinned) {
                // Never trade the stable head for an incremental snapshot.
                g_prefix_bytes.store(used);
                std::fprintf(stderr,
                             "[serve] prefix cache holds only pinned snapshots, %zuMB not cached\n",
                             bytes >> 20);
                return;
            }
            victim = g_prefixes.begin();
        }
        used -= victim->bytes;
        g_prefixes.erase(victim);
    }
    g_prefixes.push_back(PrefixEntry{std::move(ids), std::move(snap), bytes, pinned, now});
    g_prefix_bytes.store(used + bytes);
}

static void prefix_reaper_loop() {
    std::unique_lock<std::mutex> lk(g_pm);
    while (!g.stopping.load()) {
        g_pcv.wait_for(lk, std::chrono::seconds(15));
        if (g.stopping.load()) break;
        prefix_purge_locked(std::chrono::steady_clock::now());
    }
}

// Save the current engine state under `ids`, skipping when the estimated size cannot fit.
static void prefix_capture(const std::vector<int32_t>& ids, bool pinned) {
    if (!g_prefix_budget || !g.engine || ids.empty()) return;
    if (prefix_estimate_bytes(ids.size()) > g_prefix_budget) {
        std::fprintf(stderr,
                     "[serve] prefix estimate for %zu tokens exceeds cache budget, not cached\n",
                     ids.size());
        return;
    }
    try {
        prefix_store(ids, g.engine->save_snapshot(), pinned);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[serve] prefix snapshot skipped: %s\n", e.what());
    }
}

// ---------------- server configuration (<exeDir>/config.json) ----------------
struct PromptConfig {
    std::string effort_template = "Reasoning effort is set to {effort}.";
    std::string system_prompt;
    std::string assistant_prefix = "<|im_start|>assistant\n";
    std::string think_open = "<think>";
    std::string think_close = "</think>";
};
struct SamplingConfig {
    double temperature = 1.0;
    double top_p = 0.95;
    int top_k = 20;
    int max_tokens = 0;  // <= 0: generate until EOS or context full
    std::vector<std::string> stop;
};
struct IdsConfig {
    int vision_start = 248053;
    int vision_end = 248054;
    int image = 248056;
    int eos = 248044;
    int im_end = 248046;
};
static PromptConfig g_prompt;
static SamplingConfig g_sampling;
static IdsConfig g_ids;

static const char* kDefaultConfig = R"Q4CFG(
{
  "model": {
    "dir": "weights",
    "id": "qwen4-35b-a3b",
    "context": 131072,
    "expert_cache_gb": 8,
    "max_image_pixels": 1048576,
    "prefill_chunk": 2048,
    "expert_source": "int4",
    "warmup": true
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8080,
    "api_key": "",
    "queue_size": 64,
    "prefix_cache_mb": -1,
    "prefix_cache_ttl_sec": 900,
    "event_log": ""
  },
  "prompt": {
    "effort_template": "Reasoning effort is set to {effort}.",
    "system_prompt": "",
    "assistant_prefix": "<|im_start|>assistant\n",
    "think_open": "<think>",
    "think_close": "</think>"
  },
  "sampling": {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "max_tokens": 0,
    "stop": []
  },
  "tokenizer": {
    "python": "python",
    "tokd_script": ""
  },
  "ids": {
    "vision_start": 248053,
    "vision_end": 248054,
    "image": 248056,
    "eos": 248044,
    "im_end": 248046
  }
}
)Q4CFG";

static std::string jstr(const json& j, const char* sec, const char* key, const std::string& def) {
    try {
        if (j.contains(sec) && j[sec].is_object() && j[sec].contains(key) &&
            !j[sec][key].is_null())
            return j[sec][key].get<std::string>();
    } catch (...) {
    }
    return def;
}
static int jint(const json& j, const char* sec, const char* key, int def) {
    try {
        if (j.contains(sec) && j[sec].is_object() && j[sec].contains(key) &&
            j[sec][key].is_number())
            return j[sec][key].get<int>();
    } catch (...) {
    }
    return def;
}
static double jnum(const json& j, const char* sec, const char* key, double def) {
    try {
        if (j.contains(sec) && j[sec].is_object() && j[sec].contains(key) &&
            j[sec][key].is_number())
            return j[sec][key].get<double>();
    } catch (...) {
    }
    return def;
}
static bool jbool(const json& j, const char* sec, const char* key, bool def) {
    try {
        if (j.contains(sec) && j[sec].is_object() && j[sec].contains(key) &&
            j[sec][key].is_boolean())
            return j[sec][key].get<bool>();
    } catch (...) {
    }
    return def;
}

void event(const std::shared_ptr<Job>& job, const std::string& what, const std::string& extra = "") {
    std::lock_guard<std::mutex> lk(g.logm);
    if (!g.eventlog.is_open()) return;
    json e{{"ts", now_ms()}, {"id", job ? job->id : "-"}, {"event", what}};
    if (job) {
        e["prompt_tokens"] = job->prompt_tokens;
        e["completion_tokens"] = job->completion_tokens;
        e["stream"] = job->stream;
        if (!job->finish_reason.empty()) e["finish_reason"] = job->finish_reason;
        e["prefill_ms"] = job->prefill_ms;
        e["prefill_tok_s"] = job->prefill_tok_s;
        e["ttft_ms"] = job->ttft_ms;
        e["decode_ms"] = job->decode_ms;
        e["decode_tok_s"] = job->decode_tok_s;
    }
    if (!extra.empty()) e["detail"] = extra;
    g.eventlog << e.dump() << "\n";
    g.eventlog.flush();
}

const char* kSseHeaders =
    "HTTP/1.1 200 OK\r\n"
    "Content-Type: text/event-stream; charset=utf-8\r\n"
    "Cache-Control: no-cache\r\n"
    "Connection: keep-alive\r\n"
    "X-Accel-Buffering: no\r\n\r\n";

std::string http_json(int code, const json& body) {
    std::string s = "HTTP/1.1 " + std::to_string(code) + (code == 200 ? " OK" : " Error") +
                    "\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: " +
                    std::to_string(body.dump().size()) + "\r\nConnection: close\r\n\r\n" +
                    body.dump();
    return s;
}

std::string err_json(const std::string& msg, const std::string& type = "invalid_request_error") {
    return json{{"error", {{"message", msg}, {"type", type}}}}.dump();
}

bool http_body(const std::string& req, json& out) {
    auto pos = req.find("\r\n\r\n");
    if (pos == std::string::npos) return false;
    try {
        out = json::parse(req.substr(pos + 4));
        return out.is_object();
    } catch (...) {
        return false;
    }
}

bool check_auth(const std::string& req) {
    if (g.api_key.empty()) return true;
    auto pos = req.find("Authorization:");
    if (pos == std::string::npos) pos = req.find("authorization:");
    if (pos == std::string::npos) return false;
    auto end = req.find("\r\n", pos);
    return req.substr(pos, end - pos).find(g.api_key) != std::string::npos;
}

// ---------------- prompt rendering (Qwen4 chat template) ----------------
std::string render_reasoning(const json& v) {
    if (v.is_string()) return v.get<std::string>();
    if (v.is_array()) {
        std::string out;
        for (auto& b : v) {
            if (b.is_object()) {
                if (b.contains("reasoning") && b["reasoning"].is_string())
                    out += b["reasoning"].get<std::string>();
                else if (b.contains("text") && b["text"].is_string())
                    out += b["text"].get<std::string>();
            }
        }
        return out;
    }
    return "";
}

std::string render_tools(const json& tools) {
    if (!tools.is_array() || tools.empty()) return "";
    std::string s =
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (auto& tool : tools) {
        if (!tool.is_object()) continue;
        json t;
        if (tool.contains("type") && tool["type"] == "function" && tool.contains("function"))
            t = tool;
        else if (tool.contains("function"))
            t = json{{"type", "function"}, {"function", tool["function"]}};
        else
            t = json{{"type", "function"}, {"function", tool}};
        s += t.dump() + "\n";
    }
    s +=
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    return s;
}

std::string render_tool_calls(const json& calls) {
    std::string s;
    if (!calls.is_array()) return s;
    for (auto& c : calls) {
        if (!c.is_object()) continue;
        std::string name;
        json args = json::object();
        if (c.contains("function") && c["function"].is_object()) {
            name = c["function"].value("name", "");
            const json& a = c["function"].contains("arguments") ? c["function"]["arguments"]
                                                               : json::object();
            if (a.is_string()) {
                try {
                    args = json::parse(a.get<std::string>());
                } catch (...) {
                    args = json::object();
                }
            } else if (a.is_object()) {
                args = a;
            }
        } else {
            name = c.value("name", "");
        }
        s += "<tool_call>\n<function=" + name + ">\n";
        for (auto it = args.begin(); it != args.end(); ++it) {
            s += "<parameter=" + it.key() + ">\n";
            s += it.value().is_string() ? it.value().get<std::string>() : it.value().dump();
            s += "\n</parameter>\n";
        }
        s += "</function>\n</tool_call>";
    }
    return s;
}

json parse_tool_calls(const std::string& text, size_t* first_pos = nullptr) {
    json out = json::array();
    size_t pos = 0, first = std::string::npos;
    int idx = 0;
    static const std::string kOpen = "<tool_call>", kClose = "</tool_call>";
    while ((pos = text.find(kOpen, pos)) != std::string::npos) {
        auto end = text.find(kClose, pos);
        if (end == std::string::npos) break;
        if (first == std::string::npos) first = pos;
        std::string blk = text.substr(pos + kOpen.size(), end - pos - kOpen.size());
        std::string name;
        json args = json::object();
        auto fn = blk.find("<function=");
        if (fn != std::string::npos) {
            auto fe = blk.find(">", fn);
            name = trim_copy(blk.substr(fn + 10, fe - fn - 10));
            size_t p = fe + 1;
            while ((p = blk.find("<parameter=", p)) != std::string::npos) {
                auto pe = blk.find(">", p);
                if (pe == std::string::npos) break;
                std::string key = trim_copy(blk.substr(p + 11, pe - p - 11));
                auto ve = blk.find("</parameter>", pe + 1);
                if (ve == std::string::npos) break;
                std::string val = trim_copy(blk.substr(pe + 1, ve - pe - 1));
                json v;
                try {
                    v = json::parse(val);
                } catch (...) {
                    v = val;
                }
                args[key] = v;
                p = ve + 12;
            }
        }
        if (!name.empty()) {
            out.push_back(json{{"id", "call_" + std::to_string(idx++)},
                               {"type", "function"},
                               {"function", {{"name", name}, {"arguments", args.dump()}}}});
        }
        pos = end + kClose.size();
    }
    if (first_pos) *first_pos = first;
    return out;
}

std::string canon_tool_name(const std::string& name) {
    std::string out;
    for (char c : name)
        if (std::isalnum((unsigned char)c)) out.push_back((char)std::tolower((unsigned char)c));
    return out;
}

// The prompt ends with "<|im_start|>assistant\n<think>" (see build_prompt), so generated
// text starts inside the thinking block. Split it without relying on a leading <think>.
void split_think_text(const std::string& text, bool think_prefilled, const std::string& think_open,
                      const std::string& think_close, bool allow_think, std::string& reasoning,
                      std::string& content) {
    reasoning.clear();
    content.clear();
    if (!allow_think) {
        // Thinking disabled: never expose a reasoning channel. Defensively strip any literal
        // think markers the model may still emit (holding partial tags so streamed deltas stay
        // monotone), and surface everything as normal content.
        content = text;
        auto strip = [&](const std::string& m) {
            if (m.empty()) return;
            for (size_t p = 0; (p = content.find(m, p)) != std::string::npos;) content.erase(p, m.size());
        };
        strip(think_open);
        strip(think_close);
        content = hold_tool_prefix(content, think_open);
        content = hold_tool_prefix(content, think_close);
        return;
    }
    size_t start = std::string::npos;
    if (text.rfind(think_open, 0) == 0)
        start = think_open.size();
    else if (think_prefilled)
        start = 0;
    reasoning.clear();
    content.clear();
    if (start == std::string::npos) {
        content = text;
        return;
    }
    size_t tc = text.find(think_close, start);
    if (tc == std::string::npos) {
        reasoning = text.substr(start);
    } else {
        reasoning = text.substr(start, tc - start);
        content = text.substr(tc + think_close.size());
    }
}

void normalize_tool_names(json& calls, const json& tools) {
    if (!tools.is_array()) return;
    for (auto& call : calls) {
        if (!call.contains("function") || !call["function"].is_object()) continue;
        auto& fn = call["function"];
        std::string want = canon_tool_name(fn.value("name", std::string()));
        for (auto& t : tools) {
            if (!t.contains("function") || !t["function"].is_object()) continue;
            std::string declared = t["function"].value("name", std::string());
            if (!declared.empty() && canon_tool_name(declared) == want) {
                fn["name"] = declared;
                break;
            }
        }
    }
}

std::string render_content(const json& c, const std::string& pad) {
    if (c.is_string()) return c.get<std::string>();
    if (c.is_array()) {
        std::string s;
        for (auto& part : c) {
            if (!part.is_object()) continue;
            std::string type = part.value("type", "");
            if (type == "text")
                s += part.value("text", "");
            else if (type == "image_url")
                s += "<|vision_start|>" + pad + "<|vision_end|>";
        }
        return s;
    }
    return "";
}

static bool bool_like(const json& v, bool def) {
    try {
        if (v.is_boolean()) return v.get<bool>();
        if (v.is_number_integer()) return v.get<long long>() != 0;
        if (v.is_string()) {
            std::string s;
            for (char c : v.get<std::string>())
                s.push_back((char)std::tolower((unsigned char)c));
            return s == "true" || s == "1" || s == "yes" || s == "on";
        }
    } catch (...) {
    }
    return def;
}

static std::string normalize_effort(const std::string& raw) {
    std::string e;
    e.reserve(raw.size());
    for (char c : raw) e.push_back((char)std::tolower((unsigned char)c));
    if (e == "none" || e == "disabled" || e == "false" || e == "0" || e == "no")
        return "off";
    if (e == "minimal" || e == "min") return "low";
    if (e == "medium" || e == "med") return "high";
    if (e == "max") return "xhigh";
    if (e == "xhigh" || e == "high" || e == "low" || e == "off") return e;
    return "";  // unknown: keep the current value
}

bool build_prompt(const json& req, Qwen4Engine& engine, Tokd& tokd, std::vector<int32_t>& ids,
                  std::string& err, std::string& img_tmp, std::string& effort_out,
                  std::string& head_text) {
    head_text.clear();
    // Effort is client-controlled. No request value -> official template default ("high").
    std::string effort = "high";
    auto apply_effort = [&](const json& v) {
        if (!v.is_string()) return;
        std::string n = normalize_effort(v.get<std::string>());
        if (!n.empty()) effort = n;
    };
    if (req.contains("reasoning_effort")) apply_effort(req["reasoning_effort"]);
    if (req.contains("reasoning") && req["reasoning"].is_object()) {
        const auto& r = req["reasoning"];
        if (r.contains("effort")) apply_effort(r["effort"]);
        else if (r.contains("enabled") && r["enabled"].is_boolean() && !r["enabled"].get<bool>())
            effort = "off";
    }
    if (req.contains("enable_thinking"))
        effort = bool_like(req["enable_thinking"], true) ? (effort == "off" ? "high" : effort)
                                                         : "off";
    // Anthropic-style thinking control, also used by some OpenAI-compatible clients.
    if (req.contains("thinking")) {
        const auto& t = req["thinking"];
        if (t.is_boolean() || t.is_string() || t.is_number_integer()) {
            effort = bool_like(t, true) ? (effort == "off" ? "high" : effort) : "off";
        } else if (t.is_object()) {
            std::string type;
            if (t.contains("type") && t["type"].is_string())
                type = t["type"].get<std::string>();
            for (auto& c : type)
                if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            if (type == "disabled" || type == "off" || type == "none") effort = "off";
            else if (t.contains("enabled") && !bool_like(t["enabled"], true)) effort = "off";
            else if (t.contains("budget_tokens") && t["budget_tokens"].is_number_integer() &&
                     t["budget_tokens"].get<int>() <= 0)
                effort = "off";
        }
    }
    if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
        const auto& kw = req["chat_template_kwargs"];
        if (kw.contains("enable_thinking"))
            effort = bool_like(kw["enable_thinking"], true) ? (effort == "off" ? "high" : effort)
                                                            : "off";
        if (kw.contains("reasoning_effort")) apply_effort(kw["reasoning_effort"]);
    }
    effort_out = effort;
    auto messages = req.at("messages");
    json tools = req.contains("tools") ? req["tools"] : json::array();
    std::string data_url;
    for (auto& m : messages) {
        if (!m.contains("content") || !m["content"].is_array()) continue;
        for (auto& part : m["content"]) {
            if (part.value("type", "") == "image_url") {
                if (!data_url.empty()) {
                    err = "only one image per request is supported";
                    return false;
                }
                data_url = part["image_url"].value("url", "");
            }
        }
    }
    int img_tokens = 0;
    if (!data_url.empty()) {
        auto comma = data_url.find(',');
        if (data_url.rfind("data:", 0) != 0 || comma == std::string::npos) {
            err = "image_url must be a data: URL (base64)";
            return false;
        }
        std::string bytes = b64_decode(data_url.substr(comma + 1));
        if (bytes.empty()) {
            err = "empty image payload";
            return false;
        }
        img_tmp = (fs::temp_directory_path() / ("q4img_" + std::to_string(now_ms()) + "_" +
                                                std::to_string(g.seq.fetch_add(1)) + ".bin"))
                      .string();
        std::ofstream f(img_tmp, std::ios::binary);
        f.write(bytes.data(), (std::streamsize)bytes.size());
        f.close();
        try {
            img_tokens = engine.set_image(img_tmp);
        } catch (const std::exception& e) {
            err = std::string("image failed: ") + e.what();
            return false;
        }
    }
    std::string pad;
    for (int i = 0; i < img_tokens; ++i) pad += "<|image_pad|>";

    std::string effort_line = g_prompt.effort_template;
    auto ep = effort_line.find("{effort}");
    if (ep != std::string::npos) effort_line.replace(ep, 8, effort);
    std::string s = "<|im_start|>system\n" + effort_line;
    std::string tools_text = render_tools(tools);
    if (!tools_text.empty()) s += "\n\n" + tools_text;
    s += "<|im_end|>\n";
    if (!g_prompt.system_prompt.empty())
        s += "<|im_start|>system\n" + g_prompt.system_prompt + "<|im_end|>\n";
    head_text = s;  // stable system/tools prefix, cacheable across turns

    for (auto& m : messages) {
        std::string role = m.value("role", "user");
        if (role == "developer") role = "system";
        if (role == "system" || role == "user") {
            s += "<|im_start|>" + role + "\n" + render_content(m.value("content", json("")), pad) +
                 "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string reasoning;
            if (m.contains("reasoning_content")) reasoning = render_reasoning(m["reasoning_content"]);
            else if (m.contains("reasoning")) reasoning = render_reasoning(m["reasoning"]);
            std::string content = trim_copy(render_content(m.value("content", json("")), ""));
            reasoning = trim_copy(reasoning);
            std::string calls = m.contains("tool_calls") ? render_tool_calls(m["tool_calls"]) : "";
            s += "<|im_start|>assistant\n" + g_prompt.think_open;
            if (effort == "off" && reasoning.empty())
                s += g_prompt.think_close;
            else
                s += reasoning + g_prompt.think_close;
            s += content + calls + "<|im_end|>\n";
        } else if (role == "tool") {
            s += "<|im_start|>tool\n" + render_content(m.value("content", json("")), pad) +
                 "\n<|im_end|>\n";
        }
    }
    s += g_prompt.assistant_prefix + g_prompt.think_open;
    if (effort == "off") s += g_prompt.think_close;

    json enc = tokd.call(json{{"op", "encode"}, {"text", s}});
    if (!enc.contains("ids")) {
        err = "tokenizer error: " + enc.value("error", "unknown");
        return false;
    }
    ids.clear();
    for (auto& v : enc["ids"]) ids.push_back(v.get<int32_t>());
    if (img_tokens > 0) {
        bool has_start = false, has_end = false, has_img = false;
        for (auto id : ids) {
            if (id == g_ids.vision_start) has_start = true;
            if (id == g_ids.vision_end) has_end = true;
            if (id == g_ids.image) has_img = true;
        }
        if (!has_start || !has_end || !has_img) {
            err = "configured ids.vision_start/vision_end/image do not match the tokenizer";
            return false;
        }
    }
    return true;
}

}  // namespace

// ---------------- worker ----------------
static void worker_loop() {
    for (;;) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock<std::mutex> lk(g.qm);
            g.qcv.wait(lk, [] { return !g.queue.empty() || g.stopping.load(); });
            if (g.queue.empty()) {
                if (g.stopping.load()) break;
                continue;
            }
            job = g.queue.front();
            g.queue.pop_front();
        }
        g.active++;
        job->t_start_us = now_us();
        event(job, "started");
        auto t0 = std::chrono::steady_clock::now();
        std::string err, img_tmp;
        try {
            json req = job->req;
            std::vector<int32_t> ids;
            std::string effort, head_text;
            bool built =
                build_prompt(req, *g.engine, *g.tokd, ids, err, img_tmp, effort, head_text);
            if (!img_tmp.empty()) {
                std::error_code ec;
                fs::remove(img_tmp, ec);
            }
            if (!built) {
                std::lock_guard<std::mutex> lk(job->m);
                job->error = err;
            } else {
                try {
                    job->prompt_tokens = (int)ids.size();
                    job->effort = effort;
                    job->model = req.value("model", g.model_id);
                    job->created = now_ms() / 1000;
                    bool greedy = req.value("temperature", (float)g_sampling.temperature) <= 1e-5f;
                    float temp = req.value("temperature", (float)g_sampling.temperature);
                    float top_p = req.value("top_p", (float)g_sampling.top_p);
                    int top_k = req.value("top_k", g_sampling.top_k);
                    // max_tokens / max_completion_tokens <= 0 means "until EOS or context full".
                    int max_new = g_sampling.max_tokens;
                    if (req.contains("max_tokens") && req["max_tokens"].is_number_integer())
                        max_new = req["max_tokens"].get<int>();
                    else if (req.contains("max_completion_tokens") &&
                             req["max_completion_tokens"].is_number_integer())
                        max_new = req["max_completion_tokens"].get<int>();
                    if (max_new < 0) max_new = 0;
                    job->max_new = max_new;
                    std::vector<std::string> stops;
                    if (req.contains("stop")) {
                        if (req["stop"].is_string()) stops.push_back(req["stop"].get<std::string>());
                        else if (req["stop"].is_array())
                            for (auto& x : req["stop"])
                                if (x.is_string()) stops.push_back(x.get<std::string>());
                    } else {
                        stops = g_sampling.stop;
                    }
                    bool mm_prompt = false;
                    for (auto id : ids)
                        if (id == Qwen4Engine::kImageToken) {
                            mm_prompt = true;
                            break;
                        }
                    std::vector<int32_t> head_ids;
                    if (!mm_prompt && g_prefix_budget > 0 && !head_text.empty()) {
                        json h = g.tokd->call(json{{"op", "encode"}, {"text", head_text}});
                        if (h.contains("ids")) {
                            for (auto& v : h["ids"]) head_ids.push_back(v.get<int32_t>());
                            if (head_ids.size() > ids.size() ||
                                !std::equal(head_ids.begin(), head_ids.end(), ids.begin()))
                                head_ids.clear();
                        }
                    }
                    size_t reuse = 0;
                    if (!mm_prompt && g_prefix_budget > 0) {
                        auto snap = prefix_lookup(ids, reuse);
                        if (snap) {
                            try {
                                g.engine->load_snapshot(snap);
                                g.prefix_hits.fetch_add(1);
                                g.prefix_tokens.fetch_add((long long)reuse);
                            } catch (const std::exception& ex) {
                                // Drop the cache and fall back to a full prefill.
                                std::fprintf(stderr, "[serve] prefix restore failed: %s\n", ex.what());
                                prefix_clear();
                                reuse = 0;
                            }
                        }
                    }
                    job->reuse_tokens = (int)reuse;
                    auto t_pref0 = now_us();
                    if (mm_prompt) {
                        g.engine->prefill(ids);
                    } else if (reuse > 0) {
                        if (reuse < ids.size())
                            g.engine->prefill_continue(
                                std::vector<int32_t>(ids.begin() + reuse, ids.end()));
                    } else if (!head_ids.empty() && head_ids.size() < ids.size()) {
                        g.engine->prefill(head_ids);
                        prefix_capture(head_ids, true);
                        g.engine->prefill_continue(
                            std::vector<int32_t>(ids.begin() + head_ids.size(), ids.end()));
                    } else {
                        g.engine->prefill(ids);
                    }
                    if (!mm_prompt && g_prefix_budget > 0 && reuse < ids.size())
                        prefix_capture(ids, false);
                    auto t_pref1 = now_us();
                    job->prefill_ms = (t_pref1 - job->t_start_us) / 1000.0;
                    job->prep_ms = (t_pref0 - job->t_start_us) / 1000.0;
                    int processed = std::max(1, job->prompt_tokens - job->reuse_tokens);
                    job->prefill_tok_s =
                        job->prefill_ms > 1 ? processed / (job->prefill_ms / 1000.0) : 0.0;
                    auto emit = [&](json d) {
                        std::lock_guard<std::mutex> lk(job->m);
                        if (!job->first_delta) {
                            job->first_delta = true;
                            job->ttft_ms = (now_us() - job->t_start_us) / 1000.0;
                        }
                        job->deltas.push_back(std::move(d));
                        job->cv.notify_all();
                    };
                    uint64_t rng = 0x9E3779B97F4A7C15ull ^ (uint64_t)now_ms();
                    int32_t next = g.engine->sample(greedy, temp, top_k, top_p, &rng);
                    std::vector<int32_t> outp;
                    std::string emitted_reason, emitted_content, full_text;
                    bool tool_hold = false;
                    std::string reason = "length";
                    int step = 0;
                    for (;; ++step) {
                        if (max_new > 0 && step >= max_new) {
                            reason = "length";
                            break;
                        }
                        if (job->cancelled.load()) {
                            reason = "cancelled";
                            break;
                        }
                        if (next == g_ids.eos || next == g_ids.im_end) {
                            reason = "stop";
                            break;
                        }
                        outp.push_back(next);
                        json d = g.tokd->call(json{{"op", "decode"}, {"ids", outp}});
                        if (d.contains("error"))
                            throw std::runtime_error("tokenizer decode failed: " +
                                                     d["error"].dump());
                        full_text = d.value("text", "");
                        std::string reasoning, content;
                        split_think_text(full_text, effort != "off", g_prompt.think_open,
                                         g_prompt.think_close, effort != "off", reasoning, content);
                        if (!tool_hold) {
                            auto tp = content.find("<tool_call>");
                            if (tp != std::string::npos) {
                                content.resize(tp);
                                tool_hold = true;
                            } else {
                                content = hold_tool_prefix(content, "<tool_call>");
                            }
                        } else {
                            content.clear();
                        }
                        bool stopped = false;
                        for (auto& sp : stops) {
                            auto p = content.find(sp, emitted_content.size());
                            if (p != std::string::npos) {
                                if (p > emitted_content.size()) {
                                    std::string add = content.substr(emitted_content.size(),
                                                                      p - emitted_content.size());
                                    trim_partial_utf8(add);
                                    if (!add.empty()) {
                                        emitted_content = content.substr(0, p);
                                        emit(json{{"content", add}});
                                    }
                                }
                                reason = "stop";
                                stopped = true;
                                break;
                            }
                        }
                        if (stopped) break;
                        if (reasoning.size() > emitted_reason.size() &&
                            reasoning.rfind(emitted_reason, 0) == 0) {
                            std::string add = hold_partial_output(reasoning.substr(emitted_reason.size()));
                            if (!add.empty()) {
                                emitted_reason += add;
                                emit(json{{"reasoning_content", add}});
                            }
                        }
                        if (content.size() > emitted_content.size() &&
                            content.rfind(emitted_content, 0) == 0) {
                            std::string add = hold_partial_output(content.substr(emitted_content.size()));
                            if (!add.empty()) {
                                emitted_content += add;
                                emit(json{{"content", add}});
                                g.tokens.fetch_add(1);
                            }
                        }
                        g.engine->decode_step(next);
                        next = g.engine->sample(greedy, temp, top_k, top_p, &rng);
                    }
                    json calls = parse_tool_calls(full_text);
                    if (job->req.contains("tools")) normalize_tool_names(calls, job->req["tools"]);
                    std::string reasoning_final, final_content;
                    split_think_text(full_text, effort != "off", g_prompt.think_open,
                                     g_prompt.think_close, effort != "off", reasoning_final,
                                     final_content);
                    auto tp = final_content.find("<tool_call>");
                    if (tp != std::string::npos) final_content.resize(tp);
                    final_content = hold_partial_output(std::move(final_content));
                    reasoning_final = hold_partial_output(std::move(reasoning_final));
                    std::string content_final = trim_copy(final_content);
                    if (content_final.size() > emitted_content.size() &&
                        content_final.rfind(emitted_content, 0) == 0) {
                        std::string add = content_final.substr(emitted_content.size());
                        if (!add.empty()) {
                            emitted_content = content_final;
                            emit(json{{"content", add}});
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(job->m);
                        job->content = content_final;
                        job->reasoning = trim_copy(reasoning_final);
                        job->tool_calls = calls;
                        job->completion_tokens = (int)outp.size();
                        job->finish_reason = calls.empty() ? reason : "tool_calls";
                        job->decode_ms = (now_us() - t_pref1) / 1000.0;
                        job->decode_tok_s =
                            job->decode_ms > 1 ? job->completion_tokens / (job->decode_ms / 1000.0)
                                               : 0.0;
                    }
                    g.pref_tokens.fetch_add(job->prompt_tokens);
                    g.dec_tokens.fetch_add(job->completion_tokens);
                    g.pref_us.fetch_add((long long)(job->prefill_ms * 1000));
                    g.dec_us.fetch_add((long long)(job->decode_ms * 1000));
                    std::fprintf(stderr,
                                 "[req %s] effort=%s prompt=%d reuse=%d max_new=%d prefill=%.0fms "
                                 "(%.0f tok/s) ttft=%.0fms decode=%d tok (%.1f tok/s) finish=%s\n",
                                 job->id.c_str(), job->effort.c_str(), job->prompt_tokens,
                                 job->reuse_tokens, job->max_new, job->prefill_ms,
                                 job->prefill_tok_s, job->ttft_ms, job->completion_tokens,
                                 job->decode_tok_s, job->finish_reason.c_str());
                } catch (const q4eng::ContextLengthError& e) {
                    std::lock_guard<std::mutex> lk(job->m);
                    job->error = e.what();
                    job->error_code = "context_length_exceeded";
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lk(job->m);
                    job->error = e.what();
                } catch (...) {
                    std::lock_guard<std::mutex> lk(job->m);
                    job->error = "internal error";
                }
            }
        } catch (const q4eng::ContextLengthError& e) {
            std::lock_guard<std::mutex> lk(job->m);
            job->error = e.what();
            job->error_code = "context_length_exceeded";
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(job->m);
            job->error = e.what();
        } catch (...) {
            std::lock_guard<std::mutex> lk(job->m);
            job->error = "internal error";
        }
        try {
            bool ok, cancelled;
            {
                std::lock_guard<std::mutex> lk(job->m);
                job->finished = true;
                job->cv.notify_all();
                ok = job->error.empty() && job->finish_reason != "cancelled";
                cancelled = job->finish_reason == "cancelled";
            }
            if (ok)
                g.completed.fetch_add(1);
            else if (cancelled)
                g.cancelled.fetch_add(1);
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
            event(job, "finished", "ms=" + std::to_string(ms));
        } catch (...) {
        }
        g.active--;
    }
}

// ---------------- HTTP handlers ----------------
static std::shared_ptr<Job> enqueue(const json& req, bool stream, std::string& err) {
    {
        std::lock_guard<std::mutex> lk(g.qm);
        if (g.queue.size() >= g.max_queue) {
            err = "server busy: queue full";
            return nullptr;
        }
    }
    auto job = std::make_shared<Job>();
    job->id = "chatcmpl-" + std::to_string(g.seq.fetch_add(1));
    job->req = req;
    job->stream = stream;
    job->created = now_ms() / 1000;
    job->model = req.value("model", g.model_id);
    {
        std::lock_guard<std::mutex> lk(g.qm);
        g.queue.push_back(job);
    }
    g.qcv.notify_one();
    g.requests.fetch_add(1);
    event(job, "queued");
    return job;
}

static json chunk_json(const Job& job, const json& delta, const json& finish,
                       const json& usage = json()) {
    json ch{{"id", job.id},
            {"object", "chat.completion.chunk"},
            {"created", job.created},
            {"model", job.model},
            {"choices", json::array({{{"index", 0}, {"delta", delta}, {"finish_reason", finish}}})}};
    if (!usage.is_null()) ch["usage"] = usage;
    return ch;
}

static void sse_write(rt::WriteCallback& write, const json& j) {
    write("data: " + j.dump() + "\n\n");
}

int main(int argc, char** argv) {
    fs::path exe_dir = fs::absolute(argv[0]).parent_path();
    fs::path cfg_path = exe_dir / "config.json";
    json cfg;
    try {
        if (!fs::exists(cfg_path)) {
            std::ofstream f(cfg_path);
            f << kDefaultConfig;
            std::fprintf(stderr, "[serve] wrote default config: %s\n", cfg_path.string().c_str());
        }
        std::ifstream f(cfg_path);
        cfg = json::parse(f);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[serve] config error (%s): %s\n", cfg_path.string().c_str(),
                     e.what());
        return 2;
    }

    std::string model_dir =
        jstr(cfg, "model", "dir", "D:/models/transformers/Qwen4-35B-A3B/weights");
    g.model_id = jstr(cfg, "model", "id", "qwen4-35b-a3b");
    int ctx = jint(cfg, "model", "context", 131072);
    int cache_gb = jint(cfg, "model", "expert_cache_gb", 6);
    int max_image_pixels = jint(cfg, "model", "max_image_pixels", 1048576);
    int prefill_chunk = jint(cfg, "model", "prefill_chunk", 2048);
    std::string expert_source = jstr(cfg, "model", "expert_source", "int4");
    bool warmup = jbool(cfg, "model", "warmup", true);
    std::string host = jstr(cfg, "server", "host", "127.0.0.1");
    int port = jint(cfg, "server", "port", 8080);
    g.api_key = jstr(cfg, "server", "api_key", "");
    g.max_queue = (size_t)jint(cfg, "server", "queue_size", 64);
    int prefix_mb = jint(cfg, "server", "prefix_cache_mb", -1);
    g_prefix_budget =
        prefix_mb < 0 ? prefix_default_budget(ctx) : (size_t)prefix_mb * 1024 * 1024;
    g_prefix_pin_cap = g_prefix_budget / 8;
    if (g_prefix_budget && g_prefix_pin_cap < (size_t)(32 << 20)) g_prefix_pin_cap = 32 << 20;
    if (g_prefix_pin_cap > g_prefix_budget) g_prefix_pin_cap = g_prefix_budget;
    g_prefix_ttl_sec = std::max(0, jint(cfg, "server", "prefix_cache_ttl_sec", 900));
    std::string event_log = jstr(cfg, "server", "event_log", "");
    std::string python = jstr(cfg, "tokenizer", "python", "python");
    std::string tokd_override = jstr(cfg, "tokenizer", "tokd_script", "");
    g_prompt.effort_template = jstr(cfg, "prompt", "effort_template", g_prompt.effort_template);
    g_prompt.system_prompt = jstr(cfg, "prompt", "system_prompt", "");
    g_prompt.assistant_prefix = jstr(cfg, "prompt", "assistant_prefix", g_prompt.assistant_prefix);
    g_prompt.think_open = jstr(cfg, "prompt", "think_open", g_prompt.think_open);
    g_prompt.think_close = jstr(cfg, "prompt", "think_close", g_prompt.think_close);
    g_sampling.temperature = jnum(cfg, "sampling", "temperature", 1.0);
    g_sampling.top_p = jnum(cfg, "sampling", "top_p", 0.95);
    g_sampling.top_k = jint(cfg, "sampling", "top_k", 20);
    g_sampling.max_tokens = jint(cfg, "sampling", "max_tokens", 512);
    g.default_max_new = g_sampling.max_tokens;
    if (cfg.contains("sampling") && cfg["sampling"].contains("stop") &&
        cfg["sampling"]["stop"].is_array())
        for (auto& x : cfg["sampling"]["stop"])
            if (x.is_string()) g_sampling.stop.push_back(x.get<std::string>());
    g_ids.vision_start = jint(cfg, "ids", "vision_start", g_ids.vision_start);
    g_ids.vision_end = jint(cfg, "ids", "vision_end", g_ids.vision_end);
    g_ids.image = jint(cfg, "ids", "image", g_ids.image);
    g_ids.eos = jint(cfg, "ids", "eos", g_ids.eos);
    g_ids.im_end = jint(cfg, "ids", "im_end", g_ids.im_end);

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") model_dir = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = std::stoi(next());
        else if (a == "--ctx") ctx = std::stoi(next());
        else if (a == "--cache-gb") cache_gb = std::stoi(next());
        else if (a == "--max-image-pixels") max_image_pixels = std::stoi(next());
        else if (a == "--prefill-chunk") prefill_chunk = std::stoi(next());
        else if (a == "--queue") g.max_queue = (size_t)std::stoi(next());
        else if (a == "--api-key") g.api_key = next();
        else if (a == "--event-log") event_log = next();
        else if (a == "--model-id") g.model_id = next();
        else if (a == "--max-new") {
            g.default_max_new = std::stoi(next());
            g_sampling.max_tokens = g.default_max_new;
        } else if (a == "--python") python = next();
        else if (a == "--no-warmup") warmup = false;
        else if (a == "--help") {
            std::printf(
                "usage: q4serve [options]\n"
                "  Reads <exeDir>/config.json on startup (created with defaults if missing).\n"
                "  CLI flags override config values.\n"
                "  --model DIR --host H --port N --ctx N --cache-gb N --max-image-pixels N\n"
                "  --queue N --api-key KEY --event-log FILE --model-id NAME\n"
                "  --max-new N (0 = generate until EOS or context full)\n"
                "  --python PATH --no-warmup\n");
            return 0;
        }
    }

    if (!event_log.empty()) {
        fs::path p = fs::path(event_log);
        if (p.is_relative()) p = exe_dir / p;
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        g.eventlog.open(p, std::ios::app);
        std::fprintf(stderr, "[serve] event log: %s\n", p.string().c_str());
    }

    fs::path tokd_path;
    if (!tokd_override.empty()) {
        fs::path p = fs::path(tokd_override);
        if (p.is_relative()) p = exe_dir / p;
        if (fs::exists(p)) tokd_path = fs::absolute(p);
    }
    if (tokd_path.empty()) {
        for (auto c : {exe_dir / "tools" / "tokd.py", fs::path("tools/tokd.py")}) {
            if (fs::exists(c)) {
                tokd_path = fs::absolute(c);
                break;
            }
        }
    }
    if (tokd_path.empty()) {
        std::fprintf(stderr, "cannot find tools/tokd.py\n");
        return 2;
    }

    std::fprintf(stderr,
                 "[serve] config: %s\n[serve] model=%s ctx=%d chunk=%d cache=%dGB "
                 "prefix_cache=%zuMB (pin=%zuMB ttl=%ds) port=%d host=%s "
                 "(effort: client-controlled)\n",
                 cfg_path.string().c_str(), model_dir.c_str(), ctx, prefill_chunk, cache_gb,
                 g_prefix_budget / (1024 * 1024), g_prefix_pin_cap / (1024 * 1024),
                 g_prefix_ttl_sec, port, host.c_str());

    std::thread worker;
    std::thread reaper;
    std::unique_ptr<Qwen4Engine> engine_holder;
    int rc = 0;
    try {
        std::fprintf(stderr, "[serve] loading engine from %s\n", model_dir.c_str());
        Qwen4Engine::Options opts;
        opts.model_dir = model_dir;
        opts.max_ctx = ctx;
        opts.expert_cache_gb = cache_gb;
        opts.max_image_pixels = max_image_pixels;
        opts.max_prefill = prefill_chunk;
        opts.expert_source = expert_source;
        opts.verbose = true;
        engine_holder = std::make_unique<Qwen4Engine>(opts);
        Qwen4Engine& engine = *engine_holder;
        g.engine = engine_holder.get();
        if (warmup) {
            std::vector<int32_t> ids = {760, 6511, 314, 9338, 369};
            engine.prefill(ids);
            engine.sample(true, 1.f, 20, 0.95f, nullptr);
            std::fprintf(stderr, "[serve] warmup done\n");
        }
        g.tokd = new Tokd();
        if (!g.tokd->start(python, tokd_path.string(), model_dir)) {
            std::fprintf(stderr, "tokenizer daemon failed to start\n");
            return 2;
        }

        worker = std::thread(worker_loop);
        reaper = std::thread(prefix_reaper_loop);

        boost::asio::io_context io;
        servic::Server http(io, host, port);
        rt::router ros;

        auto models_handler = [](std::string&, std::string& out,
                                 const std::map<std::string, std::string>&) {
            json j{{"object", "list"},
                   {"data", json::array({{{"id", g.model_id},
                                          {"object", "model"},
                                          {"created", g.started_at / 1000},
                                          {"owned_by", "q4eng"}}})}};
            out = http_json(200, j);
            return rt::FLAG_DONE;
        };
        ros.on("/v1/models", models_handler);
        ros.on("/models", models_handler);

        ros.on("/health",
               [](std::string&, std::string& out, const std::map<std::string, std::string>&) {
                   size_t qsz;
                   {
                       std::lock_guard<std::mutex> lk(g.qm);
                       qsz = g.queue.size();
                   }
                   json j{{"status", "ok"},
                          {"model", g.model_id},
                          {"queue", qsz},
                          {"active", g.active.load()},
                          {"uptime_s", (now_ms() - g.started_at) / 1000}};
                   out = http_json(200, j);
                   return rt::FLAG_DONE;
               });

        ros.on("/v1/metrics",
               [](std::string&, std::string& out, const std::map<std::string, std::string>&) {
                   size_t qsz;
                   {
                       std::lock_guard<std::mutex> lk(g.qm);
                       qsz = g.queue.size();
                   }
                   double up = (now_ms() - g.started_at) / 1000.0;
                   long long pt = g.pref_tokens.load(), dt = g.dec_tokens.load();
                   long long pu = g.pref_us.load(), du = g.dec_us.load();
                   json j{{"requests", g.requests.load()},
                          {"completed", g.completed.load()},
                          {"cancelled", g.cancelled.load()},
                          {"tokens", g.tokens.load()},
                          {"prompt_tokens_total", pt},
                          {"completion_tokens_total", dt},
                          {"avg_prefill_tok_s", pu > 0 ? pt / (pu / 1e6) : 0.0},
                          {"avg_decode_tok_s", du > 0 ? dt / (du / 1e6) : 0.0},
                          {"prefix_hits", g.prefix_hits.load()},
                          {"prefix_tokens_reused", g.prefix_tokens.load()},
                          {"prefix_cache_mb", (long long)(g_prefix_budget / (1024 * 1024))},
                          {"prefix_cache_used_mb",
                           (long long)(g_prefix_bytes / (1024 * 1024))},
                          {"prefix_cache_entries", (long long)prefix_entries()},
                          {"prefix_cache_ttl_sec", g_prefix_ttl_sec},
                          {"queue", qsz},
                          {"active", g.active.load()},
                          {"tokens_per_sec", up > 0 ? g.tokens.load() / up : 0.0}};
                   out = http_json(200, j);
                   return rt::FLAG_DONE;
               });

        ros.on_stream(
            "/v1/chat/completions",
            [](std::string& req, rt::WriteCallback write,
               const std::map<std::string, std::string>&) {
                json body;
                try {
                    if (!check_auth(req)) {
                        write(http_json(401, json::parse(err_json("invalid api key", "auth_error"))));
                        return;
                    }
                    if (!http_body(req, body) || !body.contains("messages") ||
                        !body["messages"].is_array()) {
                        write(http_json(400, json::parse(err_json("messages[] required"))));
                        return;
                    }
                    bool stream = body.value("stream", false);
                    std::string err;
                    auto job = enqueue(body, stream, err);
                    if (!job) {
                        write(http_json(429, json::parse(err_json(err, "rate_limit_error"))));
                        return;
                    }
                    bool want_usage = false;
                    if (body.contains("stream_options") && body["stream_options"].is_object())
                        want_usage = body["stream_options"].value("include_usage", false);

                    if (!stream) {
                        std::unique_lock<std::mutex> lk(job->m);
                        bool done = job->cv.wait_for(lk, std::chrono::minutes(30),
                                                     [&] { return job->finished; });
                        if (!done) {
                            job->cancelled.store(true);
                            write(http_json(504, json::parse(err_json(
                                                     "request timed out", "timeout_error"))));
                            return;
                        }
                        if (!job->error.empty()) {
                            if (job->error_code == "context_length_exceeded") {
                                json e{{"error",
                                        {{"message", job->error},
                                         {"type", "invalid_request_error"},
                                         {"code", "context_length_exceeded"}}}};
                                write(http_json(400, e));
                            } else {
                                write(http_json(500,
                                                json::parse(err_json(job->error, "server_error"))));
                            }
                            return;
                        }
                        json message{{"role", "assistant"}};
                        message["content"] =
                            job->content.empty() ? json(nullptr) : json(job->content);
                        if (!job->reasoning.empty()) message["reasoning_content"] = job->reasoning;
                        if (!job->tool_calls.empty()) message["tool_calls"] = job->tool_calls;
                        json resp{{"id", job->id},
                                  {"object", "chat.completion"},
                                  {"created", job->created},
                                  {"model", job->model},
                                  {"choices",
                                   json::array({{{"index", 0},
                                                 {"message", message},
                                                 {"finish_reason", job->finish_reason}}})},
                                  {"usage", {{"prompt_tokens", job->prompt_tokens},
                                             {"completion_tokens", job->completion_tokens},
                                             {"total_tokens",
                                              job->prompt_tokens + job->completion_tokens}}}};
                        write(http_json(200, resp));
                        return;
                    }

                    try {
                        write(kSseHeaders);
                        write("data: " +
                              chunk_json(*job, json{{"role", "assistant"}, {"content", ""}}, json())
                                  .dump() +
                              "\n\n");
                        auto last_progress = std::chrono::steady_clock::now();
                        for (;;) {
                            std::unique_lock<std::mutex> lk(job->m);
                            bool ok = job->cv.wait_for(lk, std::chrono::seconds(15), [&] {
                                return !job->deltas.empty() || job->finished;
                            });
                            if (!ok) {
                                lk.unlock();
                                write(": ping\n\n");
                                if (std::chrono::steady_clock::now() - last_progress >
                                    std::chrono::minutes(15)) {
                                    job->cancelled.store(true);
                                    sse_write(write, json{{"error",
                                                           {{"message", "generation stalled"},
                                                            {"type", "server_error"},
                                                            {"code", "timeout"}}}});
                                    break;
                                }
                                continue;
                            }
                            while (!job->deltas.empty()) {
                                json d = std::move(job->deltas.front());
                                job->deltas.pop_front();
                                lk.unlock();
                                sse_write(write, chunk_json(*job, d, json()));
                                lk.lock();
                                last_progress = std::chrono::steady_clock::now();
                            }
                            if (job->finished) {
                                std::string reason =
                                    job->error.empty() ? job->finish_reason : "error";
                                json calls = job->tool_calls;
                                lk.unlock();
                                if (!job->error.empty()) {
                                    json e{{"message", job->error}};
                                    if (!job->error_code.empty()) {
                                        e["type"] = job->error_code == "context_length_exceeded"
                                                        ? "invalid_request_error"
                                                        : "server_error";
                                        e["code"] = job->error_code;
                                    }
                                    sse_write(write, json{{"error", e}});
                                }
                                if (!calls.empty()) {
                                    json delta_calls = json::array();
                                    for (size_t i = 0; i < calls.size(); ++i) {
                                        auto c = calls[i];
                                        c["index"] = (int)i;
                                        delta_calls.push_back(c);
                                    }
                                    sse_write(
                                        write,
                                        chunk_json(*job, json{{"tool_calls", delta_calls}}, json()));
                                }
                                sse_write(write, chunk_json(*job, json::object(), reason));
                                if (want_usage) {
                                    json u{{"id", job->id},
                                           {"object", "chat.completion.chunk"},
                                           {"created", job->created},
                                           {"model", job->model},
                                           {"choices", json::array()},
                                           {"usage",
                                            {{"prompt_tokens", job->prompt_tokens},
                                             {"completion_tokens", job->completion_tokens},
                                             {"total_tokens",
                                              job->prompt_tokens + job->completion_tokens}}}};
                                    sse_write(write, u);
                                }
                                write("data: [DONE]\n\n");
                                break;
                            }
                        }
                    } catch (...) {
                        job->cancelled.store(true);
                    }
                } catch (const std::exception& e) {
                    try {
                        write(http_json(500, json::parse(err_json(e.what(), "server_error"))));
                    } catch (...) {
                    }
                } catch (...) {
                    try {
                        write(http_json(500, json::parse(err_json("internal error", "server_error"))));
                    } catch (...) {
                    }
                }
            });
        // Clients configured with a bare host (no /v1) get a redirect to the canonical path.
        ros.on_stream("/chat/completions",
                      [](std::string&, rt::WriteCallback write,
                         const std::map<std::string, std::string>&) {
                          write("HTTP/1.1 308 Permanent Redirect\r\nLocation: /v1/chat/completions\r\n"
                                "Content-Length: 0\r\n\r\n");
                      });

        std::fprintf(stderr,
                     "[serve] OpenAI Chat API on http://%s:%d/v1  (model=%s, ctx=%d, tools=on)\n",
                     host.c_str(), port, g.model_id.c_str(), ctx);
        http.start(ros);
        io.run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fatal: %s\n", e.what());
        rc = 1;
    } catch (...) {
        std::fprintf(stderr, "fatal: unknown error\n");
        rc = 1;
    }
    g.stopping.store(true);
    g.qcv.notify_all();
    g_pcv.notify_all();
    if (worker.joinable()) worker.join();
    if (reaper.joinable()) reaper.join();
    g.engine = nullptr;
    engine_holder.reset();
    prefix_clear();  // pin memory back to the runtime before the runtime goes away
    return rc;
}
