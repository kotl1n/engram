// eg_check: does a change in the single-token decoding path change the output?
//
// The text before the tested region is processed in batches (that path does not depend on EG_ATTN or
// EG_KVSEL), then the region is decoded one token at a time, which does.  Run once with exact
// attention and once with the setting under test, and compare the two files.
//
//   eg_check -m M.gguf --text F --start P --count N -o out.f32   teacher forced: logits of N positions
//   eg_check -m M.gguf --text F --start P --count N --ref-batch 128 -o ref.f32
//                                                                 the same positions on the batch path
//   eg_check -m M.gguf --prompts F.jsonl --gen K                  greedy continuation of each prompt
//                                                                 ({"prompt": ..., "expect": ...},
//                                                                 optionally "context": a text before
//                                                                 the prompt that several prompts share)
// --state S keeps the memory after the prefill (file S, or S.<n> for prompts) and reuses it.
// --swa-full 0 keeps only the window in sliding-window layers (Gemma), which saves a lot of memory.
#include "llama.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::json;

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void quiet(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static llama_context * ctx;
static const llama_vocab * vocab;

static std::vector<llama_token> tokenize(const std::string & s) {
    std::vector<llama_token> t(s.size() + 16);
    int n = llama_tokenize(vocab, s.data(), s.size(), t.data(), t.size(), false, true);
    if (n < 0) exit(1);
    t.resize(n);
    return t;
}

// prefill, or restore what an earlier run prefilled from the same tokens
static void prefill_cached(const llama_token * t, int n, const std::string & state);

static void prefill(const llama_token * t, int n) {
    for (int i = 0; i < n; i += 512) {
        const int m = std::min(512, n - i);
        if (llama_decode(ctx, llama_batch_get_one((llama_token *) t + i, m))) {
            fprintf(stderr, "decode failed\n");
            exit(1);
        }
    }
}

static void prefill_cached(const llama_token * t, int n, const std::string & state) {
    if (!state.empty() && std::ifstream(state).good()) {
        std::vector<llama_token> saved(n + 1);
        size_t n_saved = 0;
        if (llama_state_load_file(ctx, state.c_str(), saved.data(), saved.size(), &n_saved) && (int) n_saved == n &&
            std::equal(t, t + n, saved.begin())) {
            return;
        }
        fprintf(stderr, "state file %s does not match, prefilling again\n", state.c_str());
        llama_memory_clear(llama_get_memory(ctx), true);
    }
    prefill(t, n);
    if (!state.empty() && !llama_state_save_file(ctx, state.c_str(), t, n)) {
        fprintf(stderr, "cannot write %s\n", state.c_str());
    }
}

static const float * step(llama_token t) {
    if (llama_decode(ctx, llama_batch_get_one(&t, 1))) {
        fprintf(stderr, "decode failed\n");
        exit(1);
    }
    return llama_get_logits_ith(ctx, -1);
}

int main(int argc, char ** argv) {
    std::string model, text, prompts, out, state;
    int ref_batch = 0, swa_full = 1;
    int start = 4096, count = 128, gen = 12, n_ctx = 0, threads = 4;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if      (k == "-m")        model = v;
        else if (k == "--text")    text = v;
        else if (k == "--prompts") prompts = v;
        else if (k == "-o")        out = v;
        else if (k == "--start")   start = std::stoi(v);
        else if (k == "--count")   count = std::stoi(v);
        else if (k == "--gen")     gen = std::stoi(v);
        else if (k == "--ctx")     n_ctx = std::stoi(v);
        else if (k == "--threads") threads = std::stoi(v);
        else if (k == "--state")   state = v;
        else if (k == "--ref-batch") ref_batch = std::stoi(v);
        else if (k == "--swa-full") swa_full = std::stoi(v);
        else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
    }
    llama_log_set(quiet, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * m = llama_model_load_from_file(model.c_str(), mp);
    if (!m) return 1;
    vocab = llama_model_get_vocab(m);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx ? n_ctx : 36864;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.swa_full = swa_full != 0;
    ctx = llama_init_from_model(m, cp);
    if (!ctx) return 1;

    if (!text.empty()) {
        std::ifstream f(text);
        std::stringstream ss;
        ss << f.rdbuf();
        const auto t = tokenize(ss.str());
        if ((int) t.size() < start + count + 1) {
            fprintf(stderr, "text has only %zu tokens\n", t.size());
            return 1;
        }
        double t0 = now();
        prefill_cached(t.data(), start, state);
        printf("prefill %d tokens: %.1f s\n", start, now() - t0);
        std::ofstream o(out, std::ios::binary);
        t0 = now();
        auto put = [&](int i, const float * l) {
            const int32_t next = t[start + i + 1];
            o.write((const char *) &next, sizeof(next));
            o.write((const char *) l, n_vocab * sizeof(float));
        };
        if (ref_batch) {
            llama_batch b = llama_batch_init(ref_batch, 0, 1);
            for (int i = 0; i < count; i += ref_batch) {
                const int n = std::min(ref_batch, count - i);
                b.n_tokens = n;
                for (int j = 0; j < n; ++j) {
                    b.token[j] = t[start + i + j];
                    b.pos[j] = start + i + j;
                    b.n_seq_id[j] = 1;
                    b.seq_id[j][0] = 0;
                    b.logits[j] = 1;
                }
                if (llama_decode(ctx, b)) {
                    fprintf(stderr, "decode failed\n");
                    return 1;
                }
                for (int j = 0; j < n; ++j) {
                    put(i + j, llama_get_logits_ith(ctx, j));
                }
            }
            llama_batch_free(b);
        } else {
            for (int i = 0; i < count; ++i) {
                put(i, step(t[start + i]));
            }
        }
        printf("decode: %.1f ms/token\n", 1e3 * (now() - t0) / count);
    } else {
        std::ifstream f(prompts);
        std::string line;
        int n = 0, ok = 0;
        while (std::getline(f, line)) {
            const json j = json::parse(line);
            const auto t = tokenize(j["prompt"].get<std::string>());
            llama_memory_clear(llama_get_memory(ctx), true);
            double t0 = now();
            int shared = 0;
            if (j.contains("context")) {
                const std::string text = j["context"].get<std::string>();
                const auto c = tokenize(text);
                shared = (int) c.size();
                prefill_cached(c.data(), shared,
                               state.empty() ? state : state + ".c" + std::to_string(std::hash<std::string>{}(text)));
                prefill(t.data(), (int) t.size() - 1);
            } else {
                prefill_cached(t.data(), (int) t.size() - 1, state.empty() ? state : state + "." + std::to_string(n));
            }
            const double t_pre = now() - t0;
            llama_token tok = t.back();
            std::string answer;
            t0 = now();
            for (int i = 0; i < gen; ++i) {
                const float * l = step(tok);
                tok = (llama_token) (std::max_element(l, l + n_vocab) - l);
                if (llama_vocab_is_eog(vocab, tok)) break;
                char buf[256];
                const int len = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
                if (len > 0) answer.append(buf, len);
            }
            const bool hit = answer.find(j["expect"].get<std::string>()) != std::string::npos;
            ++n;
            ok += hit;
            printf("prompt %d: %zu tokens, prefill %.0f s, %.0f ms/token, %s: %s\n", n, shared + t.size(), t_pre,
                   1e3 * (now() - t0) / gen, hit ? "OK" : "MISS", json(answer).dump().c_str());
            fflush(stdout);
        }
        printf("retrieved %d/%d\n", ok, n);
    }
    llama_free(ctx);
    llama_model_free(m);
    return 0;
}
