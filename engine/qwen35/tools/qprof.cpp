// qprof: per-operation CPU time of llama.cpp graphs.
//
//   qprof -m MODEL.gguf [--prompt N] [--gen N] [--repack 0|1] [--threads N] [--top N]
//
// Feeds --prompt pseudo-text tokens in one batch (reported as "read"), then --gen tokens one at a
// time ("generate").  The graph is cut after every computing node with the scheduler eval callback,
// so the sum is slightly higher than an unprofiled run; the unprofiled time is printed next to it.

#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Prof {
    bool on = false;
    double last = 0;
    double before_first = 0;   // decode() entry -> first scheduler question: graph build and allocation
    bool asked = false;
    std::map<std::string, std::pair<double, int>> t;
};

// "blk.12.ffn_gate.weight" -> "ffn_gate"
static std::string weight_group(const char * name) {
    std::string s = name;
    if (s.rfind("blk.", 0) == 0) s = s.substr(s.find('.', 4) + 1);
    const size_t p = s.find(".weight");
    if (p != std::string::npos) s = s.substr(0, p);
    return s;
}

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    Prof & p = *(Prof *) ud;
    if (!p.on) return false;
    if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
        t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
        return false;
    }
    if (ask) {
        if (!p.asked) { p.asked = true; const double n0 = now(); p.before_first += n0 - p.last; p.last = n0; }
        return true;
    }
    const double n = now();
    std::string key = ggml_op_name(t->op);
    if (t->op == GGML_OP_MUL_MAT && t->src[0]) {
        key += std::string(" ") + weight_group(t->src[0]->name) + " [" + ggml_type_name(t->src[0]->type) + "]";
    }
    auto & e = p.t[key];
    e.first += n - p.last;
    e.second += 1;
    p.last = n;
    return true;
}

static void quiet(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

int main(int argc, char ** argv) {
    std::string path;
    int n_prompt = 512, n_gen = 16, repack = 1, threads = 4, top = 22;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "-m") path = argv[i + 1];
        else if (a == "--prompt") n_prompt = atoi(argv[i + 1]);
        else if (a == "--gen") n_gen = atoi(argv[i + 1]);
        else if (a == "--repack") repack = atoi(argv[i + 1]);
        else if (a == "--threads") threads = atoi(argv[i + 1]);
        else if (a == "--top") top = atoi(argv[i + 1]);
    }
    llama_log_set(quiet, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = repack;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (!model) { fprintf(stderr, "cannot load model\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    Prof prof;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_prompt + 2 * n_gen + 64;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.cb_eval = cb;
    cp.cb_eval_user_data = &prof;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "cannot create context\n"); return 1; }

    std::vector<llama_token> toks(n_prompt);
    for (int i = 0; i < n_prompt; i++) toks[i] = 1000 + (i * 7919) % (n_vocab - 2000);

    auto report = [&](const char * what, double wall, double plain, int n_tok) {
        std::vector<std::pair<std::string, std::pair<double, int>>> v(prof.t.begin(), prof.t.end());
        std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.second.first > b.second.first; });
        double sum = 0;
        for (auto & e : v) sum += e.second.first;
        printf("\n== %s: %d tokens, unprofiled %.1f ms/token, profiled %.1f ms/token\n",
               what, n_tok, 1e3 * plain / n_tok, 1e3 * wall / n_tok);
        for (int i = 0; i < (int) v.size() && i < top; i++) {
            printf("%5.1f%%  %8.2f ms/tok  %s\n", 100 * v[i].second.first / sum,
                   1e3 * v[i].second.first / n_tok, v[i].first.c_str());
        }
        printf("graph build + allocation before the first node: %.2f ms/token\n", 1e3 * prof.before_first / n_tok);
        prof.t.clear();
        prof.before_first = 0;
    };

    // warm up (page in the weights)
    llama_batch b = llama_batch_get_one(toks.data(), 8);
    llama_decode(ctx, b);
    llama_memory_clear(llama_get_memory(ctx), true);

    double plain = 0, wall = 0;
    for (int pass = 0; pass < 2; pass++) {
        llama_memory_clear(llama_get_memory(ctx), true);
        prof.on = pass == 1;
        double t0 = now();
        prof.last = t0;
        prof.asked = false;
        llama_batch bp = llama_batch_get_one(toks.data(), n_prompt);
        llama_decode(ctx, bp);
        llama_synchronize(ctx);
        (pass ? wall : plain) = now() - t0;
    }
    report("read", wall, plain, n_prompt);

    plain = wall = 0;
    for (int pass = 0; pass < 2; pass++) {
        prof.on = pass == 1;
        double total = 0;
        for (int i = 0; i < n_gen; i++) {
            llama_token t = toks[i % n_prompt];
            double t0 = now();
            prof.last = t0;
            prof.asked = false;
            llama_batch bg = llama_batch_get_one(&t, 1);
            llama_decode(ctx, bg);
            llama_synchronize(ctx);
            total += now() - t0;
        }
        (pass ? wall : plain) = total;
    }
    report("generate", wall, plain, n_gen);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
