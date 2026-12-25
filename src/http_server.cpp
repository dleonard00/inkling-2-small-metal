// ============================================================================
// inkling2-http — Native C++20 Bare-Metal HTTP/1.1 + SSE Server for Inkling-2-Small
// Zero Python / Zero GIL / Zero ctypes in hot decode & SSE loop!
// O(1) Native ByteLevel BPE Detokenizer + Dedicated QOS_CLASS_USER_INTERACTIVE
// C++ GPU worker thread overlapped with per-connection TCP_NODELAY SSE threads.
// 100% OpenAI (/v1/chat/completions, /v1/completions, /v1/models, /health)
// and Anthropic (/v1/messages NS+SSE) compatible.
// ============================================================================
#include "engine.hpp"
#include "bpe_detok.hpp"
#include "mm_sidecar_client.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace ink2;

static constexpr uint32_t TOK_USER             = 200000u;
static constexpr uint32_t TOK_MODEL            = 200001u;
static constexpr uint32_t TOK_SYSTEM           = 200002u;
static constexpr uint32_t TOK_CONTENT_TEXT     = 200004u;
static constexpr uint32_t TOK_EOS              = 200006u;
static constexpr uint32_t TOK_CONTENT_THINK    = 200008u;
static constexpr uint32_t TOK_END_MESSAGE      = 200010u;
static constexpr uint32_t TOK_INVOKE_TOOL_JSON = 200049u;
static constexpr uint32_t TOK_INVOKE_TOOL_TEXT = 200057u;

static inline bool is_stop_id(uint32_t t) {
    return t == TOK_EOS;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string gen_hex_id(const char* prefix, size_t nhex) {
    static std::atomic<uint64_t> ctr{1};
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (ctr.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull);
    static const char hex[] = "0123456789abcdef";
    std::string s(prefix);
    for (size_t i = 0; i < nhex; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s.push_back(hex[(x * 0x2545F4914F6CDD1Dull >> 60) & 0xF]);
    }
    return s;
}

// ============================================================================
// Prompt-Only Tokenizer Helper Pipe (called ONCE per request before prefill!)
// ============================================================================
struct ParsedPrompt {
    bool ok = false;
    std::string error;
    std::vector<uint32_t> ids;
    bool stream = false;
    bool include_usage = false;
    int max_tokens = 1024;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    std::vector<std::string> stop_strings;
    std::string model;
};

class TokenizerClient {
public:
    pid_t pid_ = -1;
    int to_child_ = -1;
    int from_child_ = -1;
    FILE* from_fp_ = nullptr;
    std::mutex mu_;

    ~TokenizerClient() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        int p_in[2], p_out[2];
        if (pipe(p_in) != 0 || pipe(p_out) != 0) return false;
        pid_t pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            dup2(p_in[0], STDIN_FILENO);
            dup2(p_out[1], STDOUT_FILENO);
            close(p_in[0]); close(p_in[1]);
            close(p_out[0]); close(p_out[1]);
            const char* argv[] = {py_bin.c_str(), helper_script.c_str(), model_dir.c_str(), nullptr};
            execv(py_bin.c_str(), (char* const*)argv);
            _exit(127);
        }
        close(p_in[0]);
        close(p_out[1]);
        pid_ = pid;
        to_child_ = p_in[1];
        from_child_ = p_out[0];
        from_fp_ = fdopen(from_child_, "r");
        if (!from_fp_) return false;
        char buf[256];
        if (!fgets(buf, sizeof(buf), from_fp_) || strncmp(buf, "READY", 5) != 0) {
            fprintf(stderr, "[http] tokenizer_helper failed to become READY\n");
            return false;
        }
        fprintf(stderr, "[http] Prompt tokenizer helper READY (pid=%d)\n", (int)pid_);
        return true;
    }

    void stop() {
        if (to_child_ >= 0) { close(to_child_); to_child_ = -1; }
        if (from_fp_) { fclose(from_fp_); from_fp_ = nullptr; from_child_ = -1; }
        if (pid_ > 0) {
            kill(pid_, SIGTERM);
            int st = 0;
            waitpid(pid_, &st, 0);
            pid_ = -1;
        }
    }

    static bool write_all(int fd, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ssize_t w = ::write(fd, data + off, len - off);
            if (w <= 0) return false;
            off += (size_t)w;
        }
        return true;
    }

    ParsedPrompt parse_and_tokenize(const std::string& raw_body, const char* endpoint) {
        ParsedPrompt res;
        std::string line;
        line.reserve(raw_body.size() + 48);
        bool injected = false;
        for (char c : raw_body) {
            if (c == '\n' || c == '\r') {
                line.push_back(' ');
            } else {
                line.push_back(c);
                if (!injected && c == '{') {
                    line.append("\"_endpoint\":\"");
                    line.append(endpoint);
                    line.append("\",");
                    injected = true;
                }
            }
        }
        line.push_back('\n');

        std::string resp;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (to_child_ < 0 || !from_fp_) { res.error = "tokenizer helper unavailable"; return res; }
            if (!write_all(to_child_, line.data(), line.size())) { res.error = "pipe write failed"; return res; }
            char* lbuf = nullptr;
            size_t cap = 0;
            ssize_t n = getline(&lbuf, &cap, from_fp_);
            if (n > 0) resp.assign(lbuf, (size_t)n);
            free(lbuf);
        }
        if (resp.empty()) { res.error = "empty tokenizer response"; return res; }

        if (resp.find("\"error\"") != std::string::npos) {
            res.error = resp;
            return res;
        }

        auto find_val = [&](const char* key) -> size_t {
            std::string pat = std::string("\"") + key + "\"";
            size_t p = resp.find(pat);
            if (p == std::string::npos) return std::string::npos;
            p = resp.find(':', p + pat.size());
            if (p == std::string::npos) return std::string::npos;
            ++p;
            BpeDetokenizer::skip_ws(resp, p);
            return p;
        };

        size_t p = find_val("ids");
        if (p == std::string::npos || resp[p] != '[') { res.error = "missing ids"; return res; }
        ++p;
        while (p < resp.size()) {
            BpeDetokenizer::skip_ws(resp, p);
            if (p >= resp.size() || resp[p] == ']') break;
            if (resp[p] == ',') { ++p; continue; }
            char* endp = nullptr;
            unsigned long v = std::strtoul(resp.c_str() + p, &endp, 10);
            if (!endp || endp == resp.c_str() + p) break;
            res.ids.push_back((uint32_t)v);
            p = (size_t)(endp - resp.c_str());
        }
        if ((p = find_val("stream")) != std::string::npos) res.stream = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("include_usage")) != std::string::npos) res.include_usage = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("max_tokens")) != std::string::npos) res.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
        if ((p = find_val("temperature")) != std::string::npos) res.temperature = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_p")) != std::string::npos) res.top_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_k")) != std::string::npos) res.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("seed")) != std::string::npos && resp.compare(p, 4, "null") != 0) {
            res.seed = (uint64_t)std::strtoull(resp.c_str() + p, nullptr, 10);
        } else {
            res.seed = (res.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFull)
                : 42ull;
        }
        if ((p = find_val("model")) != std::string::npos && resp[p] == '"') {
            BpeDetokenizer::parse_json_string(resp, p, res.model);
        }
        if ((p = find_val("stop")) != std::string::npos && resp[p] == '[') {
            ++p;
            while (p < resp.size()) {
                BpeDetokenizer::skip_ws(resp, p);
                if (p >= resp.size() || resp[p] == ']') break;
                if (resp[p] == ',') { ++p; continue; }
                std::string st;
                if (!BpeDetokenizer::parse_json_string(resp, p, st)) break;
                if (!st.empty()) res.stop_strings.push_back(std::move(st));
            }
        }
        res.ok = !res.ids.empty();
        return res;
    }
};

// ============================================================================
// Inkling-2 O(1) Token-ID State Machine (Thinking / Text / Tool Call JSON)
// ============================================================================
struct InklingTokenState {
    enum Mode { IDLE, HEADER, THINKING, TEXT, TOOL_JSON, TOOL_TEXT };
    Mode mode = IDLE;
    StreamDetok think_detok;
    StreamDetok text_detok;
    StreamDetok tool_detok;
    std::string tool_buf;
    std::vector<std::string> completed_tool_jsons;

    // Feeds 1 token ID; appends any incremental thinking or text delta to out_think / out_text.
    void feed(uint32_t tid, const BpeDetokenizer& detok, std::string& out_think, std::string& out_text) {
        if (tid == TOK_MODEL) {
            flush_current(out_think, out_text);
            mode = HEADER; // Suppress pre-channel tool name until <|content_text|>/<|content_thinking|>/<|content_invoke_tool_json|>
            return;
        }
        if (tid == TOK_CONTENT_THINK) {
            flush_current(out_think, out_text);
            mode = THINKING;
            return;
        }
        if (tid == TOK_CONTENT_TEXT) {
            flush_current(out_think, out_text);
            mode = TEXT;
            return;
        }
        if (tid == TOK_INVOKE_TOOL_JSON) {
            flush_current(out_think, out_text);
            tool_buf.clear();
            tool_detok.clear();
            mode = TOOL_JSON;
            return;
        }
        if (tid == TOK_INVOKE_TOOL_TEXT) {
            flush_current(out_think, out_text);
            tool_buf.clear();
            tool_detok.clear();
            mode = TOOL_TEXT;
            return;
        }
        if (tid == TOK_END_MESSAGE) {
            flush_current(out_think, out_text);
            if (mode == TOOL_JSON && !tool_buf.empty()) {
                completed_tool_jsons.push_back(tool_buf);
                tool_buf.clear();
            }
            mode = IDLE;
            return;
        }
        if (tid >= 200000u) return;
        if (mode == HEADER) return;

        const std::string& raw = detok.bytes_of(tid);
        if (mode == THINKING) {
            out_think.append(think_detok.push_bytes(raw));
        } else if (mode == TOOL_JSON || mode == TOOL_TEXT) {
            tool_buf.append(tool_detok.push_bytes(raw));
        } else {
            if (mode == IDLE) mode = TEXT;
            out_text.append(text_detok.push_bytes(raw));
        }
    }

    void flush_current(std::string& out_think, std::string& out_text) {
        if (mode == THINKING) {
            out_think.append(think_detok.flush());
            think_detok.clear();
        } else if (mode == TEXT) {
            out_text.append(text_detok.flush());
            text_detok.clear();
        } else if (mode == TOOL_JSON || mode == TOOL_TEXT) {
            tool_buf.append(tool_detok.flush());
            tool_detok.clear();
        }
    }

    void finalize(std::string& out_think, std::string& out_text) {
        flush_current(out_think, out_text);
        if (mode == TOOL_JSON && !tool_buf.empty()) {
            completed_tool_jsons.push_back(tool_buf);
            tool_buf.clear();
        }
        mode = IDLE;
    }
};

// ============================================================================
// Request / Event Queue between HTTP I/O Threads and C++ GPU Worker Thread
// ============================================================================
struct StreamEvent {
    enum Type { TOKENS, DONE } type = TOKENS;
    uint32_t toks[128] = {};
    int n_toks = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    bool finish_length = false;
};

struct GenRequest {
    std::vector<uint32_t> prompt_ids;
    bool has_mm = false;
    std::vector<int32_t> mm_positions;
    std::vector<uint16_t> mm_embeds_bf16;
    int max_tokens = 1024;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<StreamEvent> q;

    void push_event(const StreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(ev);
        }
        q_cv.notify_one();
    }

    bool pop_event(StreamEvent& out) {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !q.empty(); });
        out = q.front();
        q.pop_front();
        return true;
    }

    // Returns false on timeout (for SSE keepalives during long prefills)
    bool pop_event_timeout(StreamEvent& out, int timeout_ms) {
        std::unique_lock<std::mutex> lk(q_mu);
        if (!q_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return !q.empty(); })) {
            return false;
        }
        out = q.front();
        q.pop_front();
        return true;
    }
};

struct ActiveSlot {
    uint32_t slot_id = 0;
    uint32_t span = 1;
    std::shared_ptr<GenRequest> req;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    uint32_t last_tok = 0;
    bool dspark_ready = true;
};

class NativeEngineWorker {
public:
    static constexpr uint32_t MAX_ACTIVE = Inkling2Engine::MAX_SLOTS; // 64 elastic slots (c64@4K, c32@8K, c16@16K, c8@32K!)

    Inkling2Engine* eng = nullptr;
    bool enable_dspark = true;

    std::mutex pend_mu;
    std::condition_variable pend_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::atomic<bool> stop_flag{false};
    std::atomic<uint32_t> open_conns{0};
    std::atomic<uint32_t> inflight_tok{0};

    std::map<uint32_t, ActiveSlot> active;
    std::vector<uint32_t> prefix_tokens;
    uint32_t prefix_slot = MAX_ACTIVE - 1u;
    uint32_t prefix_span = 0u;
    // Move 37 R8: Zero-Cost <5 ms Exact-Repeat Prefix Cache (0.00 GiB extra GPU KV RAM!)
    std::vector<uint32_t> exact_tokens;
    uint32_t exact_slot = 0u;
    uint32_t exact_span = 0u;
    Inkling2Engine::ExactStateSnap exact_snap;
    bool exact_valid = false;
    // Fast-path greedy visible-prefix snapshot (covers <|message_model|><|content_text|> + first visible cycle!)
    Inkling2Engine::ExactStateSnap exact_vis_snap;
    std::vector<uint32_t> exact_vis_toks;
    bool exact_vis_valid = false;
    bool exact_vis_armed = false;
    std::thread worker_thread;

    // Lock-free atomic stats snapshots for /health
    std::atomic<double> st_total_ms{0.0}, st_bank0_ms{0.0}, st_bank1_ms{0.0}, st_prop_ms{0.0};
    std::atomic<uint64_t> st_acc{0}, st_prop{0}, st_emitted{0}, st_cycles{0}, st_ng_hits{0}, st_ng_acc{0};

    void start(Inkling2Engine* e, bool dspark) {
        eng = e;
        enable_dspark = dspark;
        worker_thread = std::thread([this]() { run(); });
    }

    void shutdown() {
        stop_flag.store(true);
        pend_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
    }

    void submit(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
        }
        pend_cv.notify_one();
    }

    void sync_stats() {
        st_total_ms.store(eng->stats.total_ms, std::memory_order_relaxed);
        st_bank0_ms.store(eng->stats.bank0_ms, std::memory_order_relaxed);
        st_bank1_ms.store(eng->stats.bank1_ms, std::memory_order_relaxed);
        st_prop_ms.store(eng->stats.dspark_prop_ms, std::memory_order_relaxed);
        st_acc.store(eng->stats.draft_accepted, std::memory_order_relaxed);
        st_prop.store(eng->stats.draft_proposed, std::memory_order_relaxed);
        st_emitted.store(eng->stats.tokens_emitted, std::memory_order_relaxed);
        st_cycles.store(eng->stats.spec_cycles, std::memory_order_relaxed);
        st_ng_hits.store(eng->ngram_hits, std::memory_order_relaxed);
        st_ng_acc.store(eng->ngram_accepted, std::memory_order_relaxed);
    }

    bool handle_tokens(ActiveSlot& sl, const uint32_t* toks, int n) {
        if (sl.req->cancelled.load(std::memory_order_relaxed)) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = false;
            sl.req->push_event(done);
            return true;
        }
        StreamEvent ev;
        ev.type = StreamEvent::TOKENS;
        ev.prompt_tokens = sl.prompt_tokens;
        ev.cached_tokens = sl.cached_tokens;
        bool finished = false;
        bool fin_len = false;
        for (int i = 0; i < n; ++i) {
            uint32_t t = toks[i];
            if (is_stop_id(t)) {
                finished = true;
                fin_len = false;
                break;
            }
            sl.gen_tokens++;
            sl.last_tok = t;
            ev.toks[ev.n_toks++] = t;
            if ((int)sl.gen_tokens >= sl.req->max_tokens) {
                finished = true;
                fin_len = true;
                break;
            }
        }
        ev.gen_tokens = sl.gen_tokens;
        if (ev.n_toks > 0) sl.req->push_event(ev);
        if (finished) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = fin_len;
            sl.req->push_event(done);
            return true;
        }
        return false;
    }

    static uint64_t span_mask(uint32_t base, uint32_t span) {
        if (span == 0u || base >= MAX_ACTIVE) return 0ull;
        if (span >= MAX_ACTIVE || base + span >= 64u) {
            uint64_t m = 0ull;
            for (uint32_t i = 0u; i < span && base + i < MAX_ACTIVE; ++i) m |= (1ull << (base + i));
            return m;
        }
        return ((1ull << span) - 1ull) << base;
    }

    uint32_t req_total_reserve(uint32_t plen, int max_toks) const {
        uint32_t max_lim = eng->max_ctx_limit;
        if (plen >= max_lim) return max_lim;
        uint32_t rem = max_lim - plen;
        // Cap initial output reservation to 16384 so short prompts with large max_tokens retain c64 slot density
        // and never trigger unnecessary 32 GiB pool growth; active slots dynamically extend sl.span++ during decode!
        uint32_t out_res = std::min<uint32_t>((uint32_t)std::max(1, max_toks), std::min<uint32_t>(rem, 16384u));
        return plen + out_res;
    }

    uint32_t req_span(uint32_t plen, int max_toks) const {
        uint32_t tot = req_total_reserve(plen, max_toks);
        uint32_t unit = eng->unit_global_ctx();
        uint32_t sp = (tot + unit - 1u) / unit;
        return std::clamp(sp, 1u, MAX_ACTIVE);
    }

    bool ensure_slot_decode_room(ActiveSlot& sl) {
        uint32_t sid = sl.slot_id;
        uint32_t cur_pos = eng->slot_pos[sid];
        if (cur_pos >= eng->max_ctx_limit) return false;
        uint32_t cap = sl.span * eng->unit_global_ctx();
        if (cur_pos + 16u >= cap && cap < eng->global_pool_pos) {
            uint32_t nxt = sid + sl.span;
            if (nxt < MAX_ACTIVE && (active_mask() & (1ull << nxt)) == 0ull) {
                if (prefix_span > 0u && (span_mask(nxt, 1u) & span_mask(prefix_slot, prefix_span)) != 0ull) {
                    prefix_tokens.clear();
                    prefix_span = 0u;
                }
                if (exact_valid && exact_span > 0u && (span_mask(nxt, 1u) & span_mask(exact_slot, exact_span)) != 0ull) {
                    exact_valid = false;
                    exact_vis_valid = false;
                    exact_vis_armed = false;
                    exact_tokens.clear();
                }
                sl.span++;
                cap = sl.span * eng->unit_global_ctx();
            }
        }
        eng->slot_global_cap[sid] = std::min(cap, eng->max_ctx_limit);
        return cur_pos < eng->slot_global_cap[sid];
    }

    uint64_t active_mask() const {
        uint64_t m = 0ull;
        for (const auto& kv : active) m |= span_mask(kv.first, kv.second.span);
        return m;
    }

    uint32_t free_slot_count() const {
        uint64_t m = active_mask();
        uint32_t cnt = 0u;
        for (uint32_t s = 0u; s < MAX_ACTIVE; ++s) if (!(m & (1ull << s))) cnt++;
        return cnt;
    }

    int alloc_contiguous_slots(uint32_t span, uint64_t extra_reserved) const {
        uint64_t used = active_mask() | extra_reserved;
        uint64_t pfx_m = (prefix_span > 0u) ? span_mask(prefix_slot, prefix_span) : 0ull;
        uint64_t ex_m  = (exact_valid && exact_span > 0u) ? span_mask(exact_slot, exact_span) : 0ull;
        for (uint32_t s = 0u; s + span <= MAX_ACTIVE; ++s) {
            if ((span_mask(s, span) & (used | pfx_m | ex_m)) == 0ull) return (int)s;
        }
        for (uint32_t s = 0u; s + span <= MAX_ACTIVE; ++s) {
            if ((span_mask(s, span) & (used | pfx_m)) == 0ull) return (int)s;
        }
        for (uint32_t s = 0u; s + span <= MAX_ACTIVE; ++s) {
            if ((span_mask(s, span) & used) == 0ull) return (int)s;
        }
        return -1;
    }

    void admit_pending() {
        while (free_slot_count() > 0u) {
            std::vector<std::shared_ptr<GenRequest>> batch;
            {
                std::unique_lock<std::mutex> lk(pend_mu);
                if (active.empty() && pending.empty() && !stop_flag.load()) {
                    // 10 ms P-core spin-then-wait: eliminates OS thread wakeup jitter on c4/c8/c32 & warm bursts!
                    lk.unlock();
                    auto spin_t0 = std::chrono::steady_clock::now();
                    while (!stop_flag.load()) {
                        {
                            std::lock_guard<std::mutex> slk(pend_mu);
                            if (!pending.empty()) break;
                        }
                        if (std::chrono::steady_clock::now() - spin_t0 > std::chrono::milliseconds(10)) break;
                        std::this_thread::yield();
                    }
                    lk.lock();
                    if (pending.empty() && !stop_flag.load()) {
                        pend_cv.wait_for(lk, std::chrono::milliseconds(20), [&]() {
                            return !pending.empty() || stop_flag.load();
                        });
                    }
                }
                if (stop_flag.load()) return;
                if (pending.empty()) break;

                // Move 37 R8: Zero-Penalty TokGuard Burst Coalescing (packs ALL c2..c64 simultaneous bursts into ONE prefill_batch!)
                uint32_t free_cnt = free_slot_count();
                uint32_t oc = open_conns.load(std::memory_order_acquire);
                uint32_t target_bat = std::min(free_cnt, std::max(oc, 1u));
                if (pending.size() < free_cnt &&
                    (inflight_tok.load(std::memory_order_acquire) > 0u || (active.empty() && pending.size() < target_bat))) {
                    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
                        inflight_tok.load(std::memory_order_acquire) > 0u ? 60 : 6);
                    while (!stop_flag.load() && pending.size() < free_cnt) {
                        uint32_t itok = inflight_tok.load(std::memory_order_acquire);
                        uint32_t cur_oc = open_conns.load(std::memory_order_acquire);
                        uint32_t cur_tgt = std::min(free_cnt, std::max(cur_oc, 1u));
                        if (itok == 0u && pending.size() >= cur_tgt) break;
                        if (pend_cv.wait_until(lk, deadline) == std::cv_status::timeout) break;
                    }
                }
                if (stop_flag.load()) return;

                uint32_t avail = free_slot_count();
                uint32_t sum_toks = 0u;
                while (!pending.empty() && batch.size() < avail) {
                    auto cand = pending.front();
                    if (cand->cancelled.load(std::memory_order_relaxed)) {
                        pending.pop_front();
                        continue;
                    }
                    uint32_t plen = (uint32_t)cand->prompt_ids.size();
                    uint32_t need_pos = req_total_reserve(plen, cand->max_tokens);
                    uint32_t sp = req_span(plen, cand->max_tokens);
                    bool need_solo = cand->has_mm || plen >= 512u || sp > 1u || need_pos > eng->global_pool_pos;
                    if (batch.empty()) {
                        pending.pop_front();
                        batch.push_back(std::move(cand));
                        sum_toks += plen;
                        if (need_solo) break; // multimodal, long prompt, multi-span, or pool growth -> solo
                    } else {
                        if (need_solo || sum_toks + plen > Inkling2Engine::MAX_M) break;
                        pending.pop_front();
                        batch.push_back(std::move(cand));
                        sum_toks += plen;
                    }
                }
            }
            if (batch.empty()) break;

            if (batch.size() >= 2u) {
                // Move 37 R5/R7: Multi-Slot Batched Cold Prefill (1x 366 GiB weight read for all c2..c32 concurrent prompts!)
                uint32_t n_b = (uint32_t)batch.size();
                uint32_t sids[MAX_ACTIVE] = {};
                const uint32_t* ptrs[MAX_ACTIVE] = {};
                uint32_t lens[MAX_ACTIVE] = {};
                uint32_t cached_arr[MAX_ACTIVE] = {};
                float temps[MAX_ACTIVE] = {}, topps[MAX_ACTIVE] = {};
                int topks[MAX_ACTIVE] = {};
                uint32_t first_toks[MAX_ACTIVE] = {};

                uint64_t reserved_mask = 0ull;
                for (uint32_t r = 0u; r < n_b; ++r) {
                    int s_alloc = alloc_contiguous_slots(1u, reserved_mask);
                    uint32_t sid = (s_alloc >= 0) ? (uint32_t)s_alloc : 0u;
                    reserved_mask |= (1ull << sid);
                    sids[r] = sid;
                    if (prefix_span > 0u && (span_mask(sid, 1u) & span_mask(prefix_slot, prefix_span)) != 0ull) {
                        prefix_tokens.clear();
                        prefix_span = 0u;
                    }
                    if (exact_valid && exact_span > 0u && (span_mask(sid, 1u) & span_mask(exact_slot, exact_span)) != 0ull) {
                        exact_valid = false;
                        exact_vis_valid = false;
                        exact_vis_armed = false;
                        exact_tokens.clear();
                    }
                    const auto& pids = batch[r]->prompt_ids;
                    uint32_t plen = (uint32_t)pids.size();
                    if (!prefix_tokens.empty() && prefix_span > 0u &&
                        plen > (uint32_t)prefix_tokens.size() &&
                        std::memcmp(pids.data(), prefix_tokens.data(), prefix_tokens.size() * sizeof(uint32_t)) == 0) {
                        cached_arr[r] = (uint32_t)prefix_tokens.size();
                        eng->copy_slot_state(prefix_slot, sid, cached_arr[r]);
                        ptrs[r] = pids.data() + cached_arr[r];
                        lens[r] = plen - cached_arr[r];
                    } else {
                        eng->reset_slot(sid);
                        ptrs[r] = pids.data();
                        lens[r] = plen;
                    }
                    eng->slot_global_cap[sid] = eng->unit_global_ctx();
                    temps[r] = batch[r]->temperature;
                    topps[r] = batch[r]->top_p;
                    topks[r] = batch[r]->top_k;
                    if (temps[r] > 0.0f) eng->rng.seed((uint32_t)batch[r]->seed);
                }

                eng->prefill_batch(sids, ptrs, lens, n_b, temps, topps, topks, enable_dspark, first_toks);

                for (uint32_t r = 0u; r < n_b; ++r) {
                    ActiveSlot sl;
                    sl.slot_id = sids[r];
                    sl.span = 1u;
                    sl.req = batch[r];
                    sl.prompt_tokens = (uint32_t)batch[r]->prompt_ids.size();
                    sl.cached_tokens = cached_arr[r];
                    sl.gen_tokens = 0;
                    sl.last_tok = first_toks[r];
                    sl.dspark_ready = enable_dspark;
                    if (!handle_tokens(sl, &first_toks[r], 1)) {
                        active[sids[r]] = std::move(sl);
                    }
                }
                sync_stats();
                continue;
            }

            auto req = std::move(batch[0]);
            const auto& pids = req->prompt_ids;
            uint32_t plen = (uint32_t)pids.size();
            uint32_t need_pos = req_total_reserve(plen, req->max_tokens);

            // Lazy Global KV Pool Growth (8 GiB/256K -> 16 GiB/512K -> 32 GiB/1M) when a long request arrives!
            if (need_pos > eng->global_pool_pos) {
                if (!active.empty()) {
                    std::lock_guard<std::mutex> lk(pend_mu);
                    pending.push_front(req);
                    break;
                }
                prefix_tokens.clear();
                prefix_span = 0u;
                exact_valid = false;
                exact_vis_valid = false;
                exact_vis_armed = false;
                exact_tokens.clear();
                if (!eng->grow_global_kv_pool(need_pos)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = plen;
                    done.finish_length = true;
                    req->push_event(done);
                    continue;
                }
            }
            uint32_t span = req_span(plen, req->max_tokens);

            // Move 37 R8: Zero-Cost <5 ms Exact-Repeat Prefix Cache Hit (bypassed whenever has_mm == true!)
            if (!req->has_mm && exact_valid && exact_span >= span && plen == exact_tokens.size() &&
                std::memcmp(pids.data(), exact_tokens.data(), plen * sizeof(uint32_t)) == 0 &&
                (active_mask() & span_mask(exact_slot, exact_span)) == 0ull) {
                uint32_t sid = exact_slot;
                eng->slot_global_cap[sid] = std::min(exact_span * eng->unit_global_ctx(), eng->max_ctx_limit);
                if (req->temperature <= 0.0f && exact_vis_valid && !exact_vis_toks.empty()) {
                    // Instant visible-SSE exact repeat (restores state right after first visible cycle in 0.12 ms!)
                    eng->restore_exact_snapshot(sid, exact_vis_snap, pids.data(), plen, 0.0f, 1.0f, 0);
                    eng->slot_hist[sid] = pids;
                    eng->slot_prompt_len[sid] = plen;
                    eng->hist_append(sid, exact_vis_toks.data(), (uint32_t)exact_vis_toks.size());
                    ActiveSlot sl;
                    sl.slot_id = sid;
                    sl.span = exact_span;
                    sl.req = req;
                    sl.prompt_tokens = plen;
                    sl.cached_tokens = plen;
                    sl.gen_tokens = 0;
                    sl.last_tok = exact_vis_toks.back();
                    sl.dspark_ready = enable_dspark;
                    bool done_now = handle_tokens(sl, exact_vis_toks.data(), (int)exact_vis_toks.size());
                    sync_stats();
                    if (!done_now) active[sid] = std::move(sl);
                    continue;
                }
                if (req->temperature > 0.0f) eng->rng.seed((uint32_t)req->seed);
                uint32_t first_tok = eng->restore_exact_snapshot(
                    sid, exact_snap, pids.data(), plen, req->temperature, req->top_p, req->top_k);
                ActiveSlot sl;
                sl.slot_id = sid;
                sl.span = exact_span;
                sl.req = req;
                sl.prompt_tokens = plen;
                sl.cached_tokens = plen;
                sl.gen_tokens = 0;
                sl.last_tok = first_tok;
                sl.dspark_ready = enable_dspark;
                bool done_now = handle_tokens(sl, &first_tok, 1);
                sync_stats();
                if (!done_now) active[sid] = std::move(sl);
                continue;
            }

            int free_slot = alloc_contiguous_slots(span, 0ull);
            if (free_slot < 0) {
                std::lock_guard<std::mutex> lk(pend_mu);
                pending.push_front(req);
                break;
            }
            uint32_t sid = (uint32_t)free_slot;
            if (prefix_span > 0u && (span_mask(sid, span) & span_mask(prefix_slot, prefix_span)) != 0ull) {
                prefix_tokens.clear();
                prefix_span = 0u;
            }
            if (exact_valid && exact_span > 0u && (span_mask(sid, span) & span_mask(exact_slot, exact_span)) != 0ull) {
                exact_valid = false;
                exact_vis_valid = false;
                exact_vis_armed = false;
                exact_tokens.clear();
            }

            uint32_t cached = 0;
            const uint32_t* rem_ptr = pids.data();
            uint32_t rem_len = plen;

            if (!req->has_mm && !prefix_tokens.empty() && prefix_span > 0u &&
                plen > (uint32_t)prefix_tokens.size() &&
                std::memcmp(pids.data(), prefix_tokens.data(), prefix_tokens.size() * sizeof(uint32_t)) == 0) {
                cached = (uint32_t)prefix_tokens.size();
                eng->copy_slot_state(prefix_slot, sid, cached);
                rem_ptr = pids.data() + cached;
                rem_len = plen - cached;
            } else {
                eng->reset_slot(sid);
            }
            eng->slot_global_cap[sid] = std::min(span * eng->unit_global_ctx(), eng->max_ctx_limit);

            uint32_t save_len = 0;
            uint32_t save_pbase = 0, save_pspan = 0;
            if (!req->has_mm && cached == 0u && plen >= 512u && plen <= eng->global_pool_pos / 2u) {
                // Move 37 R6: Snap at exact penultimate <|end_message|> (200010) + optional <|message_user|><|content_text|> (200000,200004)
                uint32_t turn_save = 0u;
                int seen_end = 0;
                for (uint32_t k = plen; k-- > 0u; ) {
                    if (pids[k] == 200010u) {
                        seen_end++;
                        if (seen_end == 2) {
                            uint32_t sp = k + 1u;
                            if (sp + 1u < plen && pids[sp] == 200000u) sp++;
                            if (sp + 1u < plen && pids[sp] == 200004u) sp++;
                            if (sp >= 256u && sp + 2u <= plen) turn_save = sp;
                            break;
                        }
                    }
                }
                uint32_t cand_len = (turn_save > 0u) ? turn_save : (plen - 32u);
                if (cand_len >= 256u && cand_len <= eng->global_pool_pos / 2u) {
                    uint32_t unit = eng->unit_global_ctx();
                    uint32_t psp = std::clamp((cand_len + unit - 1u) / unit, 1u, MAX_ACTIVE);
                    uint32_t pb = MAX_ACTIVE - psp;
                    uint64_t busy = active_mask() | span_mask(sid, span);
                    if ((span_mask(pb, psp) & busy) == 0ull) {
                        save_len = cand_len;
                        save_pbase = pb;
                        save_pspan = psp;
                    }
                }
            }

            if (req->temperature > 0.0f) {
                eng->rng.seed((uint32_t)req->seed);
            }

            uint32_t first_tok = 0u;
            if (req->has_mm) {
                first_tok = eng->prefill_embeds(
                    sid, pids.data(), plen,
                    req->mm_positions.data(), req->mm_embeds_bf16.data(),
                    (uint32_t)req->mm_positions.size(),
                    req->temperature, req->top_p, req->top_k,
                    enable_dspark, &req->cancelled
                );
                // Reclaim multimodal host buffers immediately after prefill
                req->mm_embeds_bf16.clear(); req->mm_embeds_bf16.shrink_to_fit();
                req->mm_positions.clear();   req->mm_positions.shrink_to_fit();
            } else {
                first_tok = eng->prefill(
                    sid, rem_ptr, rem_len,
                    req->temperature, req->top_p, req->top_k,
                    enable_dspark, nullptr, save_len, &req->cancelled
                );
            }

            if (req->cancelled.load(std::memory_order_relaxed)) {
                StreamEvent done;
                done.type = StreamEvent::DONE;
                done.prompt_tokens = plen;
                done.cached_tokens = cached;
                done.gen_tokens = 0;
                req->push_event(done);
                sync_stats();
                continue;
            }

            ActiveSlot sl;
            sl.slot_id = sid;
            sl.span = span;
            sl.req = req;
            sl.prompt_tokens = plen;
            sl.cached_tokens = cached;
            sl.gen_tokens = 0;
            sl.last_tok = first_tok;
            sl.dspark_ready = enable_dspark;

            bool done_now = handle_tokens(sl, &first_tok, 1);

            if (!req->has_mm && save_len > 0u) {
                eng->commit_prefix_checkpoint(sid, save_pbase, save_len);
                prefix_slot = save_pbase;
                prefix_span = save_pspan;
                prefix_tokens.assign(pids.begin(), pids.begin() + save_len);
                // Capture Exact-Repeat snapshot (0.25 ms, AFTER token 0 streamed -> 0.0 ms TTFT overhead on cold request!)
                eng->capture_exact_snapshot(sid, plen, first_tok, exact_snap);
                exact_slot = sid;
                exact_span = span;
                exact_tokens = pids;
                exact_valid = true;
                exact_vis_valid = false;
                exact_vis_toks = {first_tok};
                exact_vis_armed = (req->temperature <= 0.0f && first_tok >= 200000u && !done_now);
            } else if (!req->has_mm && plen >= 512u && cached > 0u) {
                // Also allow exact repeat of a warm-cached long prompt!
                eng->capture_exact_snapshot(sid, plen, first_tok, exact_snap);
                exact_slot = sid;
                exact_span = span;
                exact_tokens = pids;
                exact_valid = true;
                exact_vis_valid = false;
                exact_vis_toks = {first_tok};
                exact_vis_armed = (req->temperature <= 0.0f && first_tok >= 200000u && !done_now);
            }
            sync_stats();
            if (!done_now) {
                active[sid] = std::move(sl);
            }
        }
    }

    void run() {
        // Pin the C++ GPU worker thread directly to Apple Silicon P-Core USER_INTERACTIVE QoS!
        mm_set_qos_interactive();
        while (!stop_flag.load()) {
            admit_pending();
            if (stop_flag.load()) break;
            if (active.empty()) continue;

            // Reap cancelled streams AND enforce hard global KV span cap (dynamically extending sl.span++ when free!)
            std::vector<uint32_t> drop;
            for (auto& kv : active) {
                if (kv.second.req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = kv.second.prompt_tokens;
                    done.cached_tokens = kv.second.cached_tokens;
                    done.gen_tokens = kv.second.gen_tokens;
                    kv.second.req->push_event(done);
                    drop.push_back(kv.first);
                } else if (!ensure_slot_decode_room(kv.second)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = kv.second.prompt_tokens;
                    done.cached_tokens = kv.second.cached_tokens;
                    done.gen_tokens = kv.second.gen_tokens;
                    done.finish_length = true;
                    kv.second.req->push_event(done);
                    drop.push_back(kv.first);
                }
            }
            for (uint32_t sid : drop) active.erase(sid);
            if (active.empty()) continue;

            if (active.size() == 1) {
                auto it = active.begin();
                uint32_t sid = it->first;
                ActiveSlot& sl = it->second;
                if (enable_dspark && sl.dspark_ready) {
                    auto em = eng->decode_step_dspark(
                        sid, sl.last_tok, sl.req->temperature, sl.req->top_p, sl.req->top_k
                    );
                    sync_stats();
                    bool req_done = (em.empty() || handle_tokens(sl, em.data(), (int)em.size()));
                    if (exact_valid && exact_vis_armed && sid == exact_slot && !em.empty()) {
                        bool has_vis = false;
                        for (uint32_t t : em) {
                            exact_vis_toks.push_back(t);
                            if (t < 200000u) has_vis = true;
                        }
                        if (has_vis && exact_vis_toks.size() <= 16u) {
                            eng->capture_exact_snapshot(sid, eng->slot_pos[sid], exact_vis_toks.back(), exact_vis_snap);
                            exact_vis_valid = true;
                            exact_vis_armed = false;
                        } else if (exact_vis_toks.size() > 16u || req_done) {
                            exact_vis_armed = false;
                        }
                    }
                    if (exact_valid && sid == exact_slot && sl.gen_tokens >= 480u) {
                        exact_valid = false;
                        exact_vis_valid = false;
                        exact_vis_armed = false;
                        exact_tokens.clear();
                    }
                    if (req_done) {
                        active.erase(sid);
                    }
                } else {
                    uint32_t nt = eng->decode_step_ar(
                        sid, sl.last_tok, sl.req->temperature, sl.req->top_p, sl.req->top_k, false
                    );
                    sync_stats();
                    if (handle_tokens(sl, &nt, 1)) {
                        active.erase(sid);
                    }
                }
            } else {
                uint32_t sids[MAX_ACTIVE], toks[MAX_ACTIVE];
                float temps[MAX_ACTIVE], topps[MAX_ACTIVE];
                int topks[MAX_ACTIVE];
                uint32_t n_act = 0;
                bool all_dsp = enable_dspark;
                for (auto& kv : active) {
                    if (n_act >= MAX_ACTIVE) break;
                    sids[n_act]  = kv.first;
                    toks[n_act]  = kv.second.last_tok;
                    temps[n_act] = kv.second.req->temperature;
                    topps[n_act] = kv.second.req->top_p;
                    topks[n_act] = kv.second.req->top_k;
                    if (!kv.second.dspark_ready) all_dsp = false;
                    n_act++;
                }
                if (all_dsp) {
                    uint32_t em[MAX_ACTIVE][8] = {};
                    uint32_t cnt[MAX_ACTIVE] = {};
                    eng->decode_step_dspark_batch(sids, toks, n_act, temps, topps, topks, em, cnt);
                    sync_stats();
                    for (uint32_t i = 0; i < n_act; ++i) {
                        uint32_t sid = sids[i];
                        auto& sl = active[sid];
                        if (handle_tokens(sl, em[i], (int)cnt[i])) {
                            active.erase(sid);
                        }
                    }
                } else {
                    for (uint32_t i = 0; i < n_act; ++i) active[sids[i]].dspark_ready = false;
                    uint32_t out_toks[MAX_ACTIVE] = {};
                    eng->decode_step_batch(sids, toks, n_act, temps, topps, topks, out_toks);
                    sync_stats();
                    for (uint32_t i = 0; i < n_act; ++i) {
                        uint32_t sid = sids[i];
                        auto& sl = active[sid];
                        if (handle_tokens(sl, &out_toks[i], 1)) {
                            active.erase(sid);
                        }
                    }
                }
            }
        }
    }
};

// ============================================================================
// High-Performance HTTP/1.1 Keep-Alive + Chunked SSE Transport
// ============================================================================
struct ServerCtx {
    Inkling2Engine* eng = nullptr;
    NativeEngineWorker* worker = nullptr;
    BpeDetokenizer* detok = nullptr;
    TokenizerClient* tok_client = nullptr;
    mm_sidecar::Client* mm_client = nullptr;
    std::string model_id = "Inkling-2-Small";
    bool enable_dspark = true;
};

static constexpr size_t MAX_HTTP_HEADER_BYTES = 1ull * 1024ull * 1024ull;   // 1 MiB headers
static constexpr size_t MAX_HTTP_BODY_BYTES   = 256ull * 1024ull * 1024ull; // 256 MiB body (>= 128 MiB for multi-image & 1M prompts!)
static constexpr int    SSE_KEEPALIVE_MS      = 10000;                      // 10s SSE keepalive comment during long prefills

static bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::send(fd, data + off, len - off, 0);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool send_http_json(int fd, int status, const char* status_text, const std::string& body, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n"
        "\r\n",
        status, status_text, body.size(), keep_alive ? "keep-alive" : "close");
    if (!send_all(fd, hdr, (size_t)n)) return false;
    return send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(int fd, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: %s\r\n"
        "\r\n",
        keep_alive ? "keep-alive" : "close");
    return send_all(fd, hdr, (size_t)n);
}

static bool send_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char pre[32];
    int n = snprintf(pre, sizeof(pre), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve((size_t)n + payload.size() + 2);
    frame.append(pre, (size_t)n);
    frame.append(payload);
    frame.append("\r\n");
    return send_all(fd, frame.data(), frame.size());
}

static bool send_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    bool keep_alive = true;
    bool too_large = false;
};

static bool read_http_request(int fd, std::string& buf, HttpRequest& req) {
    size_t hdr_end = std::string::npos;
    char tmp[65536];
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return false;
        buf.append(tmp, (size_t)r);
        if (buf.size() > MAX_HTTP_HEADER_BYTES) {
            req.too_large = true;
            req.keep_alive = false;
            return true;
        }
    }
    std::string hdrs = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = hdrs.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = hdrs.substr(0, sp1);
    req.path = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool chunked = false;
    req.keep_alive = true;
    req.too_large = false;

    size_t pos = hdrs.find("\r\n");
    while (pos != std::string::npos) {
        pos += 2;
        size_t nxt = hdrs.find("\r\n", pos);
        std::string line = (nxt == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            if (k == "content-length") {
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            } else if (k == "connection") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("close") != std::string::npos) req.keep_alive = false;
            } else if (k == "transfer-encoding") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("chunked") != std::string::npos) chunked = true;
            }
        }
        pos = nxt;
    }

    req.body.clear();
    if (chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            size_t csz = (size_t)std::strtoull(buf.substr(0, crlf).c_str(), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (csz == 0) {
                while (buf.size() < 2) {
                    ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (r <= 0) return false;
                    buf.append(tmp, (size_t)r);
                }
                buf.erase(0, 2);
                break;
            }
            if (req.body.size() + csz > MAX_HTTP_BODY_BYTES) {
                req.too_large = true;
                req.keep_alive = false;
                return true;
            }
            while (buf.size() < csz + 2) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            req.body.append(buf, 0, csz);
            buf.erase(0, csz + 2);
        }
    } else if (content_length > 0) {
        if (content_length > MAX_HTTP_BODY_BYTES) {
            req.too_large = true;
            req.keep_alive = false;
            return true;
        }
        req.body.reserve(content_length);
        if (!buf.empty()) {
            size_t take = std::min(buf.size(), content_length);
            req.body.append(buf, 0, take);
            buf.erase(0, take);
        }
        while (req.body.size() < content_length) {
            size_t rem = content_length - req.body.size();
            size_t want = std::min(rem, sizeof(tmp));
            ssize_t r = ::recv(fd, tmp, want, 0);
            if (r <= 0) return false;
            req.body.append(tmp, (size_t)r);
        }
    }
    return true;
}

static std::string make_health_json(ServerCtx* sc) {
    double tot_ms = sc->worker->st_total_ms.load(std::memory_order_relaxed);
    double b0_ms  = sc->worker->st_bank0_ms.load(std::memory_order_relaxed);
    double b1_ms  = sc->worker->st_bank1_ms.load(std::memory_order_relaxed);
    double pr_ms  = sc->worker->st_prop_ms.load(std::memory_order_relaxed);
    uint64_t acc  = sc->worker->st_acc.load(std::memory_order_relaxed);
    uint64_t prop = sc->worker->st_prop.load(std::memory_order_relaxed);
    uint64_t ngh  = sc->worker->st_ng_hits.load(std::memory_order_relaxed);
    uint64_t nga  = sc->worker->st_ng_acc.load(std::memory_order_relaxed);
    double pct    = prop ? (100.0 * (double)acc / (double)prop) : 0.0;
    bool mm_run   = (sc->mm_client && sc->mm_client->is_running());
    char buf[1024];
    snprintf(buf, sizeof(buf),
        "{\"status\":\"ok\",\"model\":\"%s\",\"engine\":\"inkling-2-small-metal\",\"dspark\":%s,"
        "\"max_slots\":%u,\"max_ctx\":%u,\"global_pool_pos\":%u,"
        "\"vision\":true,\"inputs\":[\"text\",\"image\"],\"mm_sidecar_running\":%s,"
        "\"stats\":{\"total_ms\":%.2f,\"bank0_ms\":%.2f,\"bank1_ms\":%.2f,"
        "\"dspark_prop_ms\":%.2f,\"draft_accepted\":%llu,\"draft_proposed\":%llu,\"accept_pct\":%.2f,"
        "\"ngram_hits\":%llu,\"ngram_accepted\":%llu}}",
        json_escape(sc->model_id).c_str(), sc->enable_dspark ? "true" : "false",
        NativeEngineWorker::MAX_ACTIVE, sc->eng->max_ctx_limit, sc->eng->global_pool_pos,
        mm_run ? "true" : "false",
        tot_ms, b0_ms, b1_ms, pr_ms, (unsigned long long)acc, (unsigned long long)prop, pct,
        (unsigned long long)ngh, (unsigned long long)nga);
    return std::string(buf);
}

static std::string make_models_json(ServerCtx* sc) {
    long long now = (long long)time(nullptr);
    char buf[512];
    snprintf(buf, sizeof(buf),
        "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"inkling-2-small-metal\"}]}",
        json_escape(sc->model_id).c_str(), now);
    return std::string(buf);
}

static bool check_stop_hit(const std::string& tail, const std::vector<std::string>& stops) {
    for (const auto& st : stops) {
        if (tail.size() >= st.size() && tail.compare(tail.size() - st.size(), st.size(), st) == 0) {
            return true;
        }
    }
    return false;
}

// Parse tool call JSON produced by Inkling-2: {"name":"...","args":{...}}
static std::string format_tool_calls_json(const std::vector<std::string>& raw_calls) {
    std::string out = "[";
    for (size_t i = 0; i < raw_calls.size(); ++i) {
        if (i > 0) out.push_back(',');
        const std::string& rc = raw_calls[i];
        std::string name;
        std::string args = "{}";
        size_t np = rc.find("\"name\"");
        if (np != std::string::npos) {
            size_t col = rc.find(':', np);
            if (col != std::string::npos) {
                size_t p = col + 1;
                BpeDetokenizer::skip_ws(rc, p);
                BpeDetokenizer::parse_json_string(rc, p, name);
            }
        }
        size_t ap = rc.find("\"args\"");
        if (ap == std::string::npos) ap = rc.find("\"arguments\"");
        if (ap != std::string::npos) {
            size_t col = rc.find(':', ap);
            if (col != std::string::npos) {
                size_t p = col + 1;
                BpeDetokenizer::skip_ws(rc, p);
                if (p < rc.size() && rc[p] == '{') {
                    int depth = 0;
                    bool in_s = false;
                    size_t end = p;
                    while (end < rc.size()) {
                        char c = rc[end++];
                        if (in_s) {
                            if (c == '\\' && end < rc.size()) ++end;
                            else if (c == '"') in_s = false;
                        } else {
                            if (c == '"') in_s = true;
                            else if (c == '{') ++depth;
                            else if (c == '}' && --depth == 0) break;
                        }
                    }
                    args = rc.substr(p, end - p);
                }
            }
        }
        out.append("{\"id\":\"").append(gen_hex_id("call_", 12))
           .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
           .append(json_escape(name)).append("\",\"arguments\":\"")
           .append(json_escape(args)).append("\"}}");
    }
    out.push_back(']');
    return out;
}

struct TokGuard {
    NativeEngineWorker* w;
    explicit TokGuard(NativeEngineWorker* wk) : w(wk) {
        w->inflight_tok.fetch_add(1u, std::memory_order_acq_rel);
    }
    ~TokGuard() {
        if (w->inflight_tok.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            w->pend_cv.notify_one();
        }
    }
};

static bool detect_include_usage(const std::string& raw_body) {
    size_t p = raw_body.find("\"include_usage\"");
    if (p == std::string::npos) return false;
    p = raw_body.find(':', p + 15);
    if (p == std::string::npos) return false;
    ++p;
    BpeDetokenizer::skip_ws(raw_body, p);
    return (p + 4 <= raw_body.size() && raw_body.compare(p, 4, "true") == 0);
}

static bool validate_and_clamp_ctx(size_t prompt_len, int& max_tokens, uint32_t max_ctx, std::string& err_out) {
    if (prompt_len == 0) {
        err_out = "prompt must contain at least 1 token";
        return false;
    }
    if (prompt_len >= (size_t)max_ctx) {
        err_out = "prompt_tokens (" + std::to_string(prompt_len) +
                  ") exceeds maximum context length (" + std::to_string(max_ctx) + ")";
        return false;
    }
    int max_avail = (int)((size_t)max_ctx - prompt_len);
    if (max_tokens < 1) max_tokens = 1;
    if (max_tokens > max_avail) max_tokens = max_avail;
    return true;
}

static bool prepare_chat_request(ServerCtx* sc, const HttpRequest& req,
                                 const char* tok_endpoint, const char* mm_endpoint,
                                 std::shared_ptr<GenRequest>& greq_out,
                                 bool& stream_out, bool& include_usage_out,
                                 std::string& model_out, std::string& err_out) {
    greq_out = std::make_shared<GenRequest>();
    if (sc->mm_client && mm_sidecar::has_multimodal_content(req.body)) {
        // Multimodal path: lazily spawns metal-mm-sidecar on first multimodal request; text-only never enters here!
        // Match text-only /v1/messages contract: default to reasoning_effort="none" unless caller explicitly requests thinking.
        std::string mm_body_buf;
        const std::string* mm_body_ptr = &req.body;
        if (std::strcmp(mm_endpoint, "/v1/messages") == 0 &&
            req.body.find("\"thinking\"") == std::string::npos &&
            req.body.find("\"enable_thinking\"") == std::string::npos &&
            req.body.find("\"reasoning_effort\"") == std::string::npos) {
            size_t lb = req.body.find('{');
            if (lb != std::string::npos) {
                mm_body_buf.reserve(req.body.size() + 32);
                mm_body_buf.append(req.body, 0, lb + 1);
                mm_body_buf.append("\"enable_thinking\":false,");
                mm_body_buf.append(req.body, lb + 1, std::string::npos);
                mm_body_ptr = &mm_body_buf;
            }
        }
        mm_sidecar::MMResult mm = sc->mm_client->encode_raw_request(*mm_body_ptr, mm_endpoint);
        if (!mm.ok) {
            err_out = mm.error.empty() ? "multimodal encode failed" : mm.error;
            return false;
        }
        if (mm.num_mm_tokens > 0 && mm.hidden_size != H) {
            err_out = "multimodal hidden_size mismatch: got " + std::to_string(mm.hidden_size) +
                      ", expected " + std::to_string(H);
            return false;
        }
        greq_out->prompt_ids.resize(mm.input_ids.size());
        for (size_t i = 0; i < mm.input_ids.size(); ++i) {
            int32_t id = mm.input_ids[i];
            if (id < 0 || (uint32_t)id >= VOCAB_PAD) {
                err_out = "invalid token id from multimodal sidecar";
                return false;
            }
            greq_out->prompt_ids[i] = (uint32_t)id;
        }
        if (mm.num_mm_tokens > 0) {
            greq_out->has_mm = true;
            greq_out->mm_positions = std::move(mm.mm_positions);
            greq_out->mm_embeds_bf16 = std::move(mm.mm_embeds_bf16);
        }
        stream_out = mm.parsed.stream;
        include_usage_out = detect_include_usage(req.body);
        model_out = mm.parsed.model;
        greq_out->max_tokens = mm.parsed.max_tokens;
        greq_out->temperature = mm.parsed.temperature;
        greq_out->top_p = mm.parsed.top_p;
        greq_out->top_k = mm.parsed.top_k;
        greq_out->seed = mm.parsed.has_seed
            ? mm.parsed.seed
            : ((greq_out->temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFull)
                : 42ull);
        greq_out->stop_strings = std::move(mm.parsed.stop_strings);
    } else {
        // Fast text-only path — 100% untouched, zero mm-sidecar overhead!
        ParsedPrompt pp;
        {
            TokGuard tg(sc->worker);
            pp = sc->tok_client->parse_and_tokenize(req.body, tok_endpoint);
        }
        if (!pp.ok) {
            err_out = pp.error;
            return false;
        }
        greq_out->prompt_ids = std::move(pp.ids);
        stream_out = pp.stream;
        include_usage_out = pp.include_usage;
        model_out = std::move(pp.model);
        greq_out->max_tokens = pp.max_tokens;
        greq_out->temperature = pp.temperature;
        greq_out->top_p = pp.top_p;
        greq_out->top_k = pp.top_k;
        greq_out->seed = pp.seed;
        greq_out->stop_strings = std::move(pp.stop_strings);
    }
    return validate_and_clamp_ctx(greq_out->prompt_ids.size(), greq_out->max_tokens, sc->eng->max_ctx_limit, err_out);
}

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req) {
    std::shared_ptr<GenRequest> greq;
    bool stream = false, include_usage = false;
    std::string req_model, err;
    if (!prepare_chat_request(sc, req, "openai", "/v1/chat/completions", greq, stream, include_usage, req_model, err)) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(err) + "\"}", req.keep_alive);
    }
    sc->worker->submit(greq);

    std::string req_id = gen_hex_id("chatcmpl-", 16);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(req_model.empty() ? sc->model_id : req_model);

    InklingTokenState tstate;
    uint32_t pt = (uint32_t)greq->prompt_ids.size(), ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string content_tail;
        bool first_delta = true;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_timeout(ev, SSE_KEEPALIVE_MS)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string dt, dc;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    dt.clear(); dc.clear();
                    tstate.feed(ev.toks[i], *sc->detok, dt, dc);
                    if (!dt.empty() || !dc.empty()) {
                        sse_batch.append("data: {\"id\":\"").append(req_id)
                                 .append("\",\"object\":\"chat.completion.chunk\",\"created\":")
                                 .append(std::to_string(created)).append(",\"model\":\"")
                                 .append(esc_model).append("\",\"choices\":[{\"index\":0,\"delta\":{");
                        bool need_comma = false;
                        if (first_delta) {
                            sse_batch.append("\"role\":\"assistant\"");
                            need_comma = true;
                            first_delta = false;
                        }
                        if (!dt.empty()) {
                            if (need_comma) sse_batch.push_back(',');
                            sse_batch.append("\"reasoning_content\":\"").append(json_escape(dt)).append("\"");
                            need_comma = true;
                        }
                        if (!dc.empty()) {
                            if (need_comma) sse_batch.push_back(',');
                            sse_batch.append("\"content\":\"").append(json_escape(dc)).append("\"");
                        }
                        sse_batch.append("},\"finish_reason\":null}]}\n\n");
                        if (!dc.empty() && !greq->stop_strings.empty()) {
                            content_tail.append(dc);
                            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                            if (check_stop_hit(content_tail, greq->stop_strings)) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                }
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string dt, dc;
                tstate.finalize(dt, dc);
                if (!dt.empty() || !dc.empty()) {
                    std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model + "\",\"choices\":[{\"index\":0,\"delta\":{";
                    if (!dt.empty()) f.append("\"reasoning_content\":\"").append(json_escape(dt)).append("\"");
                    if (!dt.empty() && !dc.empty()) f.push_back(',');
                    if (!dc.empty()) f.append("\"content\":\"").append(json_escape(dc)).append("\"");
                    f.append("},\"finish_reason\":null}]}\n\n");
                    if (!send_chunk(fd, f)) return false;
                }
                break;
            }
        }
        if (!tstate.completed_tool_jsons.empty()) {
            finish_reason = "tool_calls";
            std::string tc_chunk = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":" +
                format_tool_calls_json(tstate.completed_tool_jsons) + "},\"finish_reason\":null}]}\n\n";
            if (!send_chunk(fd, tc_chunk)) return false;
        }
        std::string fin;
        fin.reserve(384);
        fin.append("data: {\"id\":\"").append(req_id)
           .append("\",\"object\":\"chat.completion.chunk\",\"created\":")
           .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
           .append("\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"")
           .append(finish_reason).append("\"}]");
        if (include_usage) {
            fin.append(",\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
               .append(",\"completion_tokens\":").append(std::to_string(gt))
               .append(",\"total_tokens\":").append(std::to_string(pt + gt))
               .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}");
        }
        fin.append("}\n\ndata: [DONE]\n\n");
        if (!send_chunk(fd, fin)) return false;
        return send_chunk_end(fd);
    }

    // Non-streaming OpenAI
    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                tstate.feed(ev.toks[i], *sc->detok, reasoning_acc, content_acc);
                if (!greq->stop_strings.empty() && check_stop_hit(content_acc, greq->stop_strings)) {
                    greq->cancelled.store(true);
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            tstate.finalize(reasoning_acc, content_acc);
            break;
        }
    }
    if (!tstate.completed_tool_jsons.empty()) finish_reason = "tool_calls";
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 512);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"chat.completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"")
        .append(json_escape(content_acc)).append("\"");
    if (!reasoning_acc.empty()) {
        body.append(",\"reasoning_content\":\"").append(json_escape(reasoning_acc)).append("\"");
    }
    if (!tstate.completed_tool_jsons.empty()) {
        body.append(",\"tool_calls\":").append(format_tool_calls_json(tstate.completed_tool_jsons));
    }
    body.append("},\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_openai_completions(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    {
        TokGuard tg(sc->worker);
        pp = sc->tok_client->parse_and_tokenize(req.body, "completions");
    }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }
    std::string ctx_err;
    if (!validate_and_clamp_ctx(pp.ids.size(), pp.max_tokens, sc->eng->max_ctx_limit, ctx_err)) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(ctx_err) + "\"}", req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = pp.max_tokens;
    greq->temperature = pp.temperature;
    greq->top_p = pp.top_p;
    greq->top_k = pp.top_k;
    greq->seed = pp.seed;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string req_id = gen_hex_id("cmpl-", 16);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.model.empty() ? sc->model_id : pp.model);

    StreamDetok detok;
    uint32_t pt = (uint32_t)greq->prompt_ids.size(), ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string tail;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_timeout(ev, SSE_KEEPALIVE_MS)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    if (ev.toks[i] >= 200000u) continue;
                    std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                    if (!d.empty()) {
                        sse_batch.append("data: {\"id\":\"").append(req_id)
                                 .append("\",\"object\":\"text_completion\",\"created\":")
                                 .append(std::to_string(created)).append(",\"model\":\"")
                                 .append(esc_model).append("\",\"choices\":[{\"index\":0,\"text\":\"")
                                 .append(json_escape(d)).append("\",\"finish_reason\":null}]}\n\n");
                        if (!greq->stop_strings.empty()) {
                            tail.append(d);
                            if (tail.size() > 256) tail.erase(0, tail.size() - 256);
                            if (check_stop_hit(tail, greq->stop_strings)) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                }
                if (!sse_batch.empty() && !send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail_d = detok.flush();
                if (!tail_d.empty()) {
                    std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model + "\",\"choices\":[{\"index\":0,\"text\":\"" +
                        json_escape(tail_d) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, f)) return false;
                }
                break;
            }
        }
        std::string fin = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + esc_model +
            "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" + finish_reason +
            "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(pt) +
            ",\"completion_tokens\":" + std::to_string(gt) +
            ",\"total_tokens\":" + std::to_string(pt + gt) + "}}\n\ndata: [DONE]\n\n";
        if (!send_chunk(fd, fin)) return false;
        return send_chunk_end(fd);
    }

    std::string text_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                if (ev.toks[i] >= 200000u) continue;
                text_acc.append(detok.push_bytes(sc->detok->bytes_of(ev.toks[i])));
                if (!greq->stop_strings.empty() && check_stop_hit(text_acc, greq->stop_strings)) {
                    greq->cancelled.store(true);
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            text_acc.append(detok.flush());
            break;
        }
    }
    std::string body = "{\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
        std::to_string(created) + ",\"model\":\"" + esc_model +
        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(text_acc) +
        "\",\"finish_reason\":\"" + finish_reason +
        "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(pt) +
        ",\"completion_tokens\":" + std::to_string(gt) +
        ",\"total_tokens\":" + std::to_string(pt + gt) + "}}";
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_anthropic_messages(int fd, ServerCtx* sc, const HttpRequest& req) {
    std::shared_ptr<GenRequest> greq;
    bool stream = false, include_usage = false;
    std::string req_model, err;
    if (!prepare_chat_request(sc, req, "anthropic", "/v1/messages", greq, stream, include_usage, req_model, err)) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(err) + "\"}", req.keep_alive);
    }
    sc->worker->submit(greq);

    std::string msg_id = gen_hex_id("msg_", 16);
    std::string esc_model = json_escape(req_model.empty() ? sc->model_id : req_model);

    InklingTokenState tstate;
    uint32_t pt = (uint32_t)greq->prompt_ids.size(), ct = 0, gt = 0;
    const char* stop_reason = "max_tokens";

    if (stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string start_ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + esc_model +
            "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
            std::to_string(pt) + ",\"output_tokens\":0}}}\n\n";
        if (!send_chunk(fd, start_ev)) { greq->cancelled.store(true); return false; }

        int blk_idx = -1;
        int cur_btype = -1; // 0 = thinking, 1 = text
        std::string content_tail;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_timeout(ev, SSE_KEEPALIVE_MS)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                auto emit_block = [&](int btype, const std::string& delta_str) {
                    if (delta_str.empty()) return;
                    if (btype != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_batch.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                     .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx;
                        cur_btype = btype;
                        const char* bt = (cur_btype == 0) ? "thinking" : "text";
                        sse_batch.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                 .append(std::to_string(blk_idx))
                                 .append(",\"content_block\":{\"type\":\"").append(bt).append("\",\"")
                                 .append(bt).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_batch.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                             .append(dk).append("\":\"").append(json_escape(delta_str)).append("\"}}\n\n");
                };
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    std::string dt, dc;
                    tstate.feed(ev.toks[i], *sc->detok, dt, dc);
                    if (!dt.empty()) emit_block(0, dt);
                    if (!dc.empty()) {
                        emit_block(1, dc);
                        if (!greq->stop_strings.empty()) {
                            content_tail.append(dc);
                            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                            if (check_stop_hit(content_tail, greq->stop_strings)) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                }
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { stop_reason = "end_turn"; break; }
            } else {
                stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
                break;
            }
        }
        std::string tail_ev;
        if (blk_idx >= 0) {
            tail_ev.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                   .append(std::to_string(blk_idx)).append("}\n\n");
        }
        tail_ev.append("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"")
               .append(stop_reason).append("\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":")
               .append(std::to_string(gt)).append("}}\n\n")
               .append("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        if (!send_chunk(fd, tail_ev)) return false;
        return send_chunk_end(fd);
    }

    // Non-streaming Anthropic
    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                tstate.feed(ev.toks[i], *sc->detok, reasoning_acc, content_acc);
                if (!greq->stop_strings.empty() && check_stop_hit(content_acc, greq->stop_strings)) {
                    greq->cancelled.store(true);
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) { stop_reason = "end_turn"; break; }
        } else {
            stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
            tstate.flush_current(reasoning_acc, content_acc);
            break;
        }
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 384);
    body.append("{\"id\":\"").append(msg_id).append("\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"")
        .append(esc_model).append("\",\"content\":[");
    if (!reasoning_acc.empty()) {
        body.append("{\"type\":\"thinking\",\"thinking\":\"").append(json_escape(reasoning_acc)).append("\"},");
    }
    body.append("{\"type\":\"text\",\"text\":\"").append(json_escape(content_acc))
        .append("\"}],\"stop_reason\":\"").append(stop_reason)
        .append("\",\"usage\":{\"input_tokens\":").append(std::to_string(pt))
        .append(",\"output_tokens\":").append(std::to_string(gt))
        .append(",\"cache_read_input_tokens\":").append(std::to_string(ct)).append("}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static void handle_client(int fd, ServerCtx* sc) {
    sc->worker->open_conns.fetch_add(1u, std::memory_order_acq_rel);
    struct ConnGuard {
        NativeEngineWorker* w;
        ~ConnGuard() {
            w->open_conns.fetch_sub(1u, std::memory_order_acq_rel);
            w->pend_cv.notify_one();
        }
    } cg{sc->worker};
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    while (true) {
        HttpRequest req;
        if (!read_http_request(fd, rbuf, req)) break;
        if (req.too_large) {
            send_http_json(fd, 413, "Payload Too Large", "{\"error\":\"request body exceeds 256 MiB limit\"}", false);
            break;
        }
        bool ok = false;
        if (req.method == "GET" && (req.path == "/health" || req.path == "/stats")) {
            ok = send_http_json(fd, 200, "OK", make_health_json(sc), req.keep_alive);
        } else if (req.method == "GET" && req.path == "/v1/models") {
            ok = send_http_json(fd, 200, "OK", make_models_json(sc), req.keep_alive);
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            ok = handle_openai_chat(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            ok = handle_openai_completions(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/messages") {
            ok = handle_anthropic_messages(fd, sc, req);
        } else {
            ok = send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}", req.keep_alive);
        }
        if (!ok || !req.keep_alive) break;
    }
    ::close(fd);
}

static std::atomic<int> g_listen_fd{-1};
static std::atomic<bool> g_shutdown{false};

static void on_signal(int) {
    g_shutdown.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::close(fd);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);

    const char* env_model = getenv("MODEL_DIR");
    if (!env_model || !env_model[0]) env_model = getenv("INK2_MODEL_DIR");
    std::string model_dir = env_model ? std::string(env_model)
        : (std::string(getenv("HOME") ? getenv("HOME") : ".") + "/models/thinking-machines/Inkling-2-Small");
    const char* env_mid = getenv("MODEL_ID");
    if (!env_mid || !env_mid[0]) env_mid = getenv("INK2_MODEL_ID");
    std::string model_id = env_mid ? std::string(env_mid) : "Inkling-2-Small";
    const char* env_host = getenv("HOST");
    if (!env_host || !env_host[0]) env_host = getenv("INK2_HOST");
    std::string host = env_host ? std::string(env_host) : "0.0.0.0";
    const char* env_port = getenv("PORT");
    if (!env_port || !env_port[0]) env_port = getenv("INK2_PORT");
    int port = env_port ? atoi(env_port) : 8116;
    const char* env_k = getenv("DRAFT_K");
    if (!env_k || !env_k[0]) env_k = getenv("INK2_DRAFT_K");
    int draft_k = env_k ? atoi(env_k) : 7;
    bool enable_dspark = !(getenv("INK2_NO_DSPARK") && atoi(getenv("INK2_NO_DSPARK")) != 0);
    bool use_q4_head   = !(getenv("INK2_BF16_HEAD") && atoi(getenv("INK2_BF16_HEAD")) != 0);
    std::string repo_dir = ".";
    std::string metallib;
    std::string py_bin_arg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string{}; };
        if (a == "--model" || a == "--model-dir") model_dir = next();
        else if (a == "--model-id" || a == "--model-name") model_id = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = atoi(next().c_str());
        else if (a == "--draft-k") draft_k = atoi(next().c_str());
        else if (a == "--no-dspark") enable_dspark = false;
        else if (a == "--bf16-head") use_q4_head = false;
        else if (a == "--metallib") metallib = next();
        else if (a == "--repo-dir") repo_dir = next();
        else if (a == "--python") py_bin_arg = next();
        else if (a == "--max-ctx") setenv("INK2_MAX_CTX", next().c_str(), 1);
        else if (a == "--initial-pool") setenv("INK2_INITIAL_POOL_POS", next().c_str(), 1);
        else if (a == "--max-tree-br") setenv("INK_MAX_TREE_BR", next().c_str(), 1);
        else if (a == "--max-tree-b") setenv("INK_MAX_TREE_B", next().c_str(), 1);
        else if (a == "--c4-max-m") setenv("INK_C4_MAX_M", next().c_str(), 1);
        else if (a == "--tree-penalty-ms") setenv("INK_TREE_PENALTY_MS", next().c_str(), 1);
    }

    if (metallib.empty()) {
        std::string cand = repo_dir + "/build/inkling2_small.metallib";
        if (access(cand.c_str(), R_OK) == 0) metallib = cand;
        else                                 metallib = repo_dir + "/metal";
    }

    auto t0 = std::chrono::steady_clock::now();

    // Move 37 R6: 3-Way Parallel Cold Startup (detok.load || tok_client.start || eng.init)
    BpeDetokenizer detok;
    TokenizerClient tok_client;
    std::string py_bin = py_bin_arg.empty() ? (repo_dir + "/.venv/bin/python") : py_bin_arg;
    std::string helper_py = repo_dir + "/tokenizer_helper.py";
    bool detok_ok = false, tok_ok = false;
    std::thread th_detok([&]() { detok_ok = detok.load(model_dir + "/tokenizer.json"); });
    std::thread th_tok([&]() { tok_ok = tok_client.start(py_bin, helper_py, model_dir); });

    Inkling2Engine eng;
    bool eng_ok = eng.init(model_dir, metallib, enable_dspark);
    th_detok.join();
    th_tok.join();
    if (!detok_ok) {
        fprintf(stderr, "[http] FATAL: failed to load tokenizer.json from %s\n", model_dir.c_str());
        return 1;
    }
    if (!tok_ok) {
        fprintf(stderr, "[http] FATAL: failed to start tokenizer_helper.py\n");
        return 1;
    }
    if (!eng_ok) {
        fprintf(stderr, "[http] FATAL: engine init failed\n");
        return 1;
    }
    eng.draft_k = draft_k;
    eng.use_q4_draft_head = use_q4_head;

    // Lazy shared multimodal encoder sidecar (ZERO spawn / ZERO RSS on text-only requests!)
    mm_sidecar::Config mm_cfg;
    mm_cfg.model_dir = model_dir;
    mm_cfg.family = "inkling2";
    mm_sidecar::Client mm_client(mm_cfg);

    NativeEngineWorker worker;
    worker.start(&eng, enable_dspark);

    ServerCtx sc;
    sc.eng = &eng;
    sc.worker = &worker;
    sc.detok = &detok;
    sc.tok_client = &tok_client;
    sc.mm_client = &mm_client;
    sc.model_id = model_id;
    sc.enable_dspark = enable_dspark;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(lfd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); ::close(lfd); return 1; }
    if (::listen(lfd, 128) != 0) { perror("listen"); ::close(lfd); return 1; }
    g_listen_fd.store(lfd);

    double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[inkling2-http] Ready on http://%s:%d in %.2fs (max_ctx=%u, pool=%u, vision=lazy, dspark=%d, draft_k=%d, q4_head=%d)\n",
            host.c_str(), port, ready_s, eng.max_ctx_limit, eng.global_pool_pos,
            enable_dspark ? 1 : 0, draft_k, use_q4_head ? 1 : 0);

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, (sockaddr*)&cli, &clen);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        std::thread(handle_client, cfd, &sc).detach();
    }

    mm_client.stop();
    worker.shutdown();
    tok_client.stop();
    eng.shutdown();
    return 0;
}
