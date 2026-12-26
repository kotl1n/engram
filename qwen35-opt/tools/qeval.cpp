// qeval: quality measurement for quantized GGUF models against a reference model.
//
//   qeval ref  -m REF.gguf  -d docs.jsonl -o ref.bin  [--max-tokens 384]
//   qeval cmp  -m TEST.gguf -r ref.bin    [-j out.json] [--turn OPEN --turn-end CLOSE]
//   qeval mc   -m TEST.gguf -t mc.jsonl   [-j out.json] [--limit N] [--group N --chunk 4096]
//   qeval gen  -m TEST.gguf -p prompts.jsonl -o gen.jsonl [--parallel 8] [--max-new 400]
//   qeval hstat -m MODEL.gguf -d docs.jsonl -r imatrix.gguf -o imatrix_head.gguf
//
// ref  stores, for every position of every document, the reference top-K next-token
//      log-probabilities and the true next token.
// cmp  decodes the same tokens with a test model and reports KL(ref || test),
//      top-1 agreement and next-token NLL, per category.  With --turn only the tokens inside
//      turns that start with that text are scored (up to and including the token CLOSE): some
//      instruction-tuned models were never trained to predict user turns.
// mc   scores multiple-choice items by the log-likelihood of each continuation.  --group N
//      decodes up to N items (--chunk tokens) together, one-token choices only: a model that
//      does not fit in RAM is then read from disk once per group and not once per item.
// gen  greedy batched generation (parallel sequences).

#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::json;

static constexpr int TOPK = 512;

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

[[noreturn]] static void die(const std::string & msg) {
    fprintf(stderr, "qeval: %s\n", msg.c_str());
    exit(1);
}

static void quiet_log(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

struct Args {
    std::string mode, model, docs, out, ref, tasks, prompts, json_out;
    int max_tokens = 384, n_ctx = 4096, chunk = 128, threads = 4, parallel = 8, max_new = 400, limit = 0, repack = 1, group = 1;
    std::string ctk = "f16", ctv = "f16", turn, turn_end;
};

static ggml_type parse_type(const std::string & s) {
    if (s == "f16") return GGML_TYPE_F16;
    if (s == "f32") return GGML_TYPE_F32;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    if (s == "q5_0") return GGML_TYPE_Q5_0;
    if (s == "bf16") return GGML_TYPE_BF16;
    die("unknown cache type " + s);
}

struct Model {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    int n_vocab = 0;
    llama_batch batch{};
    int chunk = 128;

    // shared: all sequences use one KV buffer of --ctx cells (for short sequences decoded together)
    Model(const Args & a, int n_seq, bool embeddings = false, bool shared = false) {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.use_extra_bufts = a.repack;  // 0: no weight repacking and no AMX kernels
        model = llama_model_load_from_file(a.model.c_str(), mp);
        if (!model) die("cannot load " + a.model);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = shared ? a.n_ctx : a.n_ctx * n_seq;
        cp.n_batch = std::max(a.chunk, n_seq);
        cp.n_ubatch = std::max(a.chunk, n_seq);
        cp.n_seq_max = n_seq;
        cp.kv_unified = shared;
        cp.swa_full = shared || cp.swa_full;
        cp.embeddings = embeddings;
        if (embeddings) cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cp.n_threads = a.threads;
        cp.n_threads_batch = a.threads;
        cp.type_k = parse_type(a.ctk);
        cp.type_v = parse_type(a.ctv);
        ctx = llama_init_from_model(model, cp);
        if (!ctx) die("cannot create context");
        vocab = llama_model_get_vocab(model);
        n_vocab = llama_vocab_n_tokens(vocab);
        chunk = cp.n_batch;
        batch = llama_batch_init(cp.n_batch, 0, 1);
    }
    ~Model() {
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
    }

    std::vector<llama_token> tokenize(const std::string & s) const {
        std::vector<llama_token> t(s.size() + 16);
        int n = llama_tokenize(vocab, s.data(), s.size(), t.data(), t.size(), false, true);
        if (n < 0) die("tokenize failed");
        t.resize(n);
        return t;
    }

    std::string piece(llama_token id) const {
        char buf[256];
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        return n > 0 ? std::string(buf, n) : std::string();
    }

    void clear() { llama_memory_clear(llama_get_memory(ctx), true); }

    void add(llama_token tok, llama_pos pos, llama_seq_id seq, bool logits) {
        int i = batch.n_tokens++;
        batch.token[i] = tok;
        batch.pos[i] = pos;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = seq;
        batch.logits[i] = logits;
    }

    void decode() {
        int rc = llama_decode(ctx, batch);
        if (rc != 0) die("llama_decode failed: " + std::to_string(rc));
    }
};

static void parallel_for(int n, int threads, const std::function<void(int)> & fn) {
    std::vector<std::thread> th;
    for (int t = 0; t < threads; t++) {
        th.emplace_back([&, t]() { for (int i = t; i < n; i += threads) fn(i); });
    }
    for (auto & x : th) x.join();
}

// log-softmax normaliser of one logit row
static double log_z(const float * l, int n) {
    float mx = l[0];
    for (int i = 1; i < n; i++) mx = std::max(mx, l[i]);
    double s = 0;
    for (int i = 0; i < n; i++) s += std::exp((double) l[i] - mx);
    return mx + std::log(s);
}

static std::vector<json> read_jsonl(const std::string & path) {
    std::ifstream f(path);
    if (!f) die("cannot open " + path);
    std::vector<json> out;
    std::string line;
    while (std::getline(f, line)) if (!line.empty()) out.push_back(json::parse(line));
    return out;
}

struct RefPos {
    int32_t next;
    float lp_next;
    float rest;                 // probability mass outside the top-K
    int32_t ids[TOPK];
    float lp[TOPK];
};

struct RefDoc {
    std::string cat;
    std::vector<llama_token> tokens;
    std::vector<RefPos> pos;    // tokens.size() - 1 entries
};

static void write_ref(const std::string & path, const std::vector<RefDoc> & docs) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) die("cannot write " + path);
    int32_t n = docs.size();
    fwrite(&n, 4, 1, f);
    for (auto & d : docs) {
        int32_t cl = d.cat.size(), nt = d.tokens.size();
        fwrite(&cl, 4, 1, f);
        fwrite(d.cat.data(), 1, cl, f);
        fwrite(&nt, 4, 1, f);
        fwrite(d.tokens.data(), sizeof(llama_token), nt, f);
        fwrite(d.pos.data(), sizeof(RefPos), d.pos.size(), f);
    }
    fclose(f);
}

static std::vector<RefDoc> read_ref(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) die("cannot read " + path);
    auto rd = [&](void * p, size_t sz) { if (fread(p, 1, sz, f) != sz) die("truncated ref file"); };
    int32_t n;
    rd(&n, 4);
    std::vector<RefDoc> docs(n);
    for (auto & d : docs) {
        int32_t cl, nt;
        rd(&cl, 4);
        d.cat.resize(cl);
        rd(&d.cat[0], cl);
        rd(&nt, 4);
        d.tokens.resize(nt);
        rd(d.tokens.data(), sizeof(llama_token) * nt);
        d.pos.resize(nt - 1);
        rd(d.pos.data(), sizeof(RefPos) * (nt - 1));
    }
    fclose(f);
    return docs;
}

// decode a document in chunks; cb(position, logits) is called for positions [0, n-1)
static void decode_doc(Model & m, const std::vector<llama_token> & tok, int threads,
                       const std::function<void(int, const float *)> & cb) {
    m.clear();
    const int n = (int) tok.size() - 1;
    for (int s = 0; s < n; s += m.chunk) {
        const int len = std::min(m.chunk, n - s);
        m.batch.n_tokens = 0;
        for (int i = 0; i < len; i++) m.add(tok[s + i], s + i, 0, true);
        m.decode();
        std::vector<const float *> rows(len);
        for (int i = 0; i < len; i++) rows[i] = llama_get_logits_ith(m.ctx, i);
        parallel_for(len, threads, [&](int i) { cb(s + i, rows[i]); });
    }
}

static int run_ref(const Args & a) {
    Model m(a, 1);
    std::vector<RefDoc> docs;
    long total = 0;
    double t0 = now();
    for (auto & j : read_jsonl(a.docs)) {
        RefDoc d;
        d.cat = j.at("cat");
        d.tokens = m.tokenize(j.at("text"));
        if ((int) d.tokens.size() > a.max_tokens) d.tokens.resize(a.max_tokens);
        if (d.tokens.size() < 32) continue;
        d.pos.resize(d.tokens.size() - 1);
        decode_doc(m, d.tokens, a.threads, [&](int p, const float * l) {
            RefPos & r = d.pos[p];
            const double z = log_z(l, m.n_vocab);
            std::vector<int32_t> idx(m.n_vocab);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + TOPK, idx.end(),
                              [&](int x, int y) { return l[x] > l[y] || (l[x] == l[y] && x < y); });
            double mass = 0;
            for (int k = 0; k < TOPK; k++) {
                r.ids[k] = idx[k];
                r.lp[k] = (float) (l[idx[k]] - z);
                mass += std::exp(l[idx[k]] - z);
            }
            r.rest = (float) std::max(0.0, 1.0 - mass);
            r.next = d.tokens[p + 1];
            r.lp_next = (float) (l[r.next] - z);
        });
        total += d.pos.size();
        docs.push_back(std::move(d));
        fprintf(stderr, "\rref %zu docs, %ld tok, %.1f tok/s ", docs.size(), total, total / (now() - t0));
    }
    fprintf(stderr, "\n");
    write_ref(a.out, docs);
    printf("{\"positions\": %ld, \"seconds\": %.1f}\n", total, now() - t0);
    return 0;
}

struct Acc {
    double kl = 0, agree = 0, nll = 0, nll_ref = 0;
    long n = 0;
    std::vector<float> kls;
    void add(double k, int a, double l, double lr) {
        kl += k; agree += a; nll += l; nll_ref += lr; n++; kls.push_back((float) k);
    }
    json report() {
        std::sort(kls.begin(), kls.end());
        auto q = [&](double p) { return kls.empty() ? 0.f : kls[std::min(kls.size() - 1, (size_t) (p * kls.size()))]; };
        return {{"n", n}, {"kl", kl / n}, {"kl_p90", q(0.90)}, {"kl_p99", q(0.99)}, {"top1", agree / n},
                {"nll", nll / n}, {"nll_ref", nll_ref / n}};
    }
};

static int run_cmp(const Args & a) {
    Model m(a, 1);
    auto docs = read_ref(a.ref);
    Acc all;
    std::map<std::string, Acc> cat;
    std::vector<json> per_doc;
    double t0 = now();
    long total = 0;
    std::vector<llama_token> open, close;
    if (!a.turn.empty()) {
        open = m.tokenize(a.turn);
        close = m.tokenize(a.turn_end);
        if (open.empty() || close.size() != 1) die("--turn needs a text and --turn-end one token");
    }
    for (auto & d : docs) {
        const int n = d.pos.size();
        // scored[i]: token i belongs to the model's answer (every token without --turn)
        std::vector<char> scored(d.tokens.size(), open.empty());
        for (size_t i = 0, inside = 0; !open.empty() && i < d.tokens.size(); ++i) {
            if (inside) {
                scored[i] = 1;
                inside = d.tokens[i] != close[0];
            } else if (i + 1 >= open.size() && std::equal(open.begin(), open.end(), d.tokens.begin() + (i + 1 - open.size()))) {
                inside = 1;   // the next token is the first one of the turn
            }
        }
        std::vector<double> kl(n), nll(n);
        std::vector<int> agree(n);
        decode_doc(m, d.tokens, a.threads, [&](int p, const float * l) {
            const RefPos & r = d.pos[p];
            const double z = log_z(l, m.n_vocab);
            double s = 0, mass = 0;
            for (int k = 0; k < TOPK; k++) {
                const double lp = r.lp[k], lq = l[r.ids[k]] - z;
                s += std::exp(lp) * (lp - lq);
                mass += std::exp(lq);
            }
            if (r.rest > 1e-12) {
                const double qrest = std::max(1.0 - mass, 1e-9);
                s += r.rest * (std::log((double) r.rest) - std::log(qrest));
            }
            kl[p] = std::max(s, 0.0);
            int best = 0;
            for (int i = 1; i < m.n_vocab; i++) if (l[i] > l[best]) best = i;
            agree[p] = best == r.ids[0];
            nll[p] = z - l[r.next];
        });
        Acc dd;
        for (int p = 0; p < n; p++) {
            if (!scored[p + 1]) continue;
            all.add(kl[p], agree[p], nll[p], -d.pos[p].lp_next);
            cat[d.cat].add(kl[p], agree[p], nll[p], -d.pos[p].lp_next);
            dd.add(kl[p], agree[p], nll[p], -d.pos[p].lp_next);
        }
        if (dd.n) per_doc.push_back({{"cat", d.cat}, {"kl", dd.kl / dd.n}, {"top1", dd.agree / dd.n}, {"n", dd.n}});
        total += n;
    }
    json out = {{"model", a.model}, {"all", all.report()}, {"tok_per_s", total / (now() - t0)}, {"cat", json::object()},
                {"docs", per_doc}};
    for (auto & kv : cat) out["cat"][kv.first] = kv.second.report();
    if (!a.json_out.empty()) std::ofstream(a.json_out) << out.dump(1) << "\n";
    printf("kl=%.5f p99=%.4f top1=%.4f nll=%.4f (ref %.4f) n=%ld tok/s=%.1f\n", all.kl / all.n,
           (double) out["all"]["kl_p99"], all.agree / all.n, all.nll / all.n, all.nll_ref / all.n, all.n,
           (double) out["tok_per_s"]);
    return 0;
}

static int run_mc(const Args & a) {
    Model m(a, std::max(a.group, 1), false, a.group > 1);
    auto items = read_jsonl(a.tasks);
    std::map<std::string, std::pair<int, int>> acc;
    std::vector<json> detail;
    std::map<std::string, int> seen;
    std::vector<uint8_t> state;
    // with -j, every item is also appended to <json>l as it is scored; a rerun continues after them
    std::ofstream log;
    size_t resume = 0, index = 0;
    if (!a.json_out.empty()) {
        std::ifstream prev(a.json_out + "l");
        for (std::string line; std::getline(prev, line); resume++) {
            json d = json::parse(line);
            acc[d.at("task")].first += d.at("pred") == d.at("gold");
            acc[d.at("task")].second++;
            detail.push_back(std::move(d));
        }
        log.open(a.json_out + "l", std::ios::app);
    }
    auto record = [&](const json & j, const std::vector<std::string> & chs, const std::vector<double> & score, size_t n_ctx_tokens) {
        const std::string task = j.at("task");
        const bool norm = j.value("norm", "") == "len";
        int best = 0;
        std::vector<double> final_score;
        for (size_t c = 0; c < chs.size(); c++) {
            final_score.push_back(norm ? score[c] / std::max<size_t>(1, chs[c].size()) : score[c]);
            if (final_score[c] > final_score[best]) best = c;
        }
        const int gold = j.at("gold");
        acc[task].first += best == gold;
        acc[task].second++;
        detail.push_back({{"task", task}, {"pred", best}, {"gold", gold}, {"score", final_score}, {"n_tokens", n_ctx_tokens}});
        if (log.is_open()) log << detail.back().dump() << std::endl;
    };
    struct Grouped { const json * j; std::vector<llama_token> ctx, first; std::vector<std::string> chs; };
    std::vector<Grouped> group;
    int group_tokens = 0;
    auto flush = [&]() {
        if (group.empty()) return;
        std::vector<int> last;
        m.clear();
        m.batch.n_tokens = 0;
        for (size_t s = 0; s < group.size(); s++) {
            const auto & ctx = group[s].ctx;
            for (size_t i = 0; i < ctx.size(); i++) m.add(ctx[i], i, s, i + 1 == ctx.size());
            last.push_back(m.batch.n_tokens - 1);
        }
        m.decode();
        for (size_t s = 0; s < group.size(); s++) {
            const float * l = llama_get_logits_ith(m.ctx, last[s]);
            const double z = log_z(l, m.n_vocab);
            std::vector<double> score;
            for (llama_token t : group[s].first) score.push_back(l[t] - z);
            record(*group[s].j, group[s].chs, score, group[s].ctx.size());
        }
        group.clear();
        group_tokens = 0;
    };
    double t0 = now();
    for (auto & j : items) {
        const std::string task = j.at("task");
        if (a.limit && seen[task] >= a.limit) continue;
        seen[task]++;
        if (index++ < resume) continue;
        auto ctx = m.tokenize(j.at("ctx"));
        std::vector<std::vector<llama_token>> ch;
        std::vector<std::string> chs;
        bool single = true;
        for (auto & c : j.at("choices")) {
            chs.push_back(c);
            ch.push_back(m.tokenize(c));
            single &= ch.back().size() == 1;
        }
        if ((int) ctx.size() > a.n_ctx - 256) ctx.erase(ctx.begin(), ctx.end() - (a.n_ctx - 256));
        if (a.group > 1) {
            if (!single) die("--group needs one-token choices");
            if ((int) ctx.size() > m.chunk) die("--chunk is smaller than one item");
            if ((int) group.size() == a.group || group_tokens + (int) ctx.size() > std::min(m.chunk, a.n_ctx)) flush();
            std::vector<llama_token> first;
            for (auto & c : ch) first.push_back(c[0]);
            group_tokens += ctx.size();
            group.push_back({&j, std::move(ctx), std::move(first), std::move(chs)});
            continue;
        }
        m.clear();
        for (int s = 0; s < (int) ctx.size(); s += m.chunk) {
            m.batch.n_tokens = 0;
            const int len = std::min<int>(m.chunk, ctx.size() - s);
            for (int i = 0; i < len; i++) m.add(ctx[s + i], s + i, 0, s + i == (int) ctx.size() - 1);
            m.decode();
        }
        const float * l = llama_get_logits_ith(m.ctx, -1);
        const double z = log_z(l, m.n_vocab);
        std::vector<double> first;
        for (auto & c : ch) first.push_back(l[c[0]] - z);
        std::vector<double> score = first;
        if (!single) {
            state.resize(llama_state_seq_get_size(m.ctx, 0));
            state.resize(llama_state_seq_get_data(m.ctx, state.data(), state.size(), 0));
            for (size_t c = 0; c < ch.size(); c++) {
                if (ch[c].size() == 1) continue;
                m.clear();
                if (!llama_state_seq_set_data(m.ctx, state.data(), state.size(), 0)) die("state restore failed");
                m.batch.n_tokens = 0;
                for (size_t i = 0; i + 1 < ch[c].size(); i++) m.add(ch[c][i], ctx.size() + i, 0, true);
                m.decode();
                for (size_t i = 0; i + 1 < ch[c].size(); i++) {
                    const float * li = llama_get_logits_ith(m.ctx, i);
                    score[c] += li[ch[c][i + 1]] - log_z(li, m.n_vocab);
                }
            }
        }
        record(j, chs, score, ctx.size());
    }
    flush();
    json out = {{"model", a.model}, {"seconds", now() - t0}, {"tasks", json::object()}, {"items", detail}};
    for (auto & kv : acc) {
        out["tasks"][kv.first] = {{"acc", (double) kv.second.first / kv.second.second}, {"n", kv.second.second}};
        printf("%s=%.4f(n=%d) ", kv.first.c_str(), (double) kv.second.first / kv.second.second, kv.second.second);
    }
    printf("seconds=%.0f\n", now() - t0);
    if (!a.json_out.empty()) std::ofstream(a.json_out) << out.dump(1) << "\n";
    return 0;
}

static int run_gen(const Args & a) {
    auto prompts = read_jsonl(a.prompts);
    if (a.limit && (int) prompts.size() > a.limit) prompts.resize(a.limit);
    const int np = a.parallel;
    Model m(a, np);
    const llama_token im_end = m.tokenize("<|im_end|>")[0];

    struct Slot { int item = -1; int pos = 0; llama_token next = 0; std::string text; int n = 0; int bidx = -1; };
    std::vector<Slot> slots(np);
    std::vector<json> results(prompts.size());
    size_t queued = 0, done = 0;
    long generated = 0;
    double t0 = now();

    auto greedy = [&](const float * l) {
        int best = 0;
        for (int i = 1; i < m.n_vocab; i++) if (l[i] > l[best]) best = i;
        return (llama_token) best;
    };
    auto finish = [&](int s, const char * why) {
        Slot & sl = slots[s];
        results[sl.item] = prompts[sl.item];
        results[sl.item]["output"] = sl.text;
        results[sl.item]["n_tokens"] = sl.n;
        results[sl.item]["stop"] = why;
        llama_memory_seq_rm(llama_get_memory(m.ctx), s, -1, -1);
        sl = Slot();
        done++;
        fprintf(stderr, "\rgen %zu/%zu, %ld tokens, %.1f tok/s ", done, prompts.size(), generated,
                generated / (now() - t0));
    };

    while (done < prompts.size()) {
        // fill free slots (prefill one sequence at a time)
        for (int s = 0; s < np; s++) {
            if (slots[s].item >= 0 || queued >= prompts.size()) continue;
            Slot & sl = slots[s];
            sl.item = queued++;
            auto t = m.tokenize(prompts[sl.item].at("prompt"));
            llama_memory_seq_rm(llama_get_memory(m.ctx), s, -1, -1);
            for (int i = 0; i < (int) t.size(); i += m.chunk) {
                m.batch.n_tokens = 0;
                const int len = std::min<int>(m.chunk, t.size() - i);
                for (int k = 0; k < len; k++) m.add(t[i + k], i + k, s, i + k == (int) t.size() - 1);
                m.decode();
            }
            sl.pos = t.size();
            sl.next = greedy(llama_get_logits_ith(m.ctx, -1));
        }
        // one decode step for all active slots
        m.batch.n_tokens = 0;
        for (int s = 0; s < np; s++) {
            Slot & sl = slots[s];
            sl.bidx = -1;
            if (sl.item < 0) continue;
            if (sl.next == im_end || llama_vocab_is_eog(m.vocab, sl.next)) { finish(s, "eos"); continue; }
            sl.text += m.piece(sl.next);
            sl.n++;
            generated++;
            if (sl.n >= a.max_new || sl.pos + 1 >= a.n_ctx) { finish(s, "length"); continue; }
            sl.bidx = m.batch.n_tokens;
            m.add(sl.next, sl.pos++, s, true);
        }
        if (m.batch.n_tokens == 0) continue;
        m.decode();
        for (int s = 0; s < np; s++) {
            if (slots[s].bidx >= 0) slots[s].next = greedy(llama_get_logits_ith(m.ctx, slots[s].bidx));
        }
    }
    fprintf(stderr, "\n");
    std::ofstream f(a.out);
    for (auto & r : results) f << r.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
    printf("{\"tokens\": %ld, \"seconds\": %.1f}\n", generated, now() - t0);
    return 0;
}

// E[h_j^2] of the final hidden state (the input of the tied output head), added to an
// imatrix as the weights of token_embd.weight so that llama-quantize uses them.
static int run_hstat(const Args & a) {
    Model m(a, 1, true);
    const int n_embd = llama_model_n_embd(m.model);
    std::vector<double> sum2(n_embd, 0.0);
    long n = 0;
    for (auto & j : read_jsonl(a.docs)) {
        auto tok = m.tokenize(j.at("text"));
        if ((int) tok.size() > a.max_tokens) tok.resize(a.max_tokens);
        m.clear();
        for (int s = 0; s < (int) tok.size(); s += m.chunk) {
            const int len = std::min<int>(m.chunk, tok.size() - s);
            m.batch.n_tokens = 0;
            for (int i = 0; i < len; i++) m.add(tok[s + i], s + i, 0, true);
            m.decode();
            for (int i = 0; i < len; i++) {
                const float * h = llama_get_embeddings_ith(m.ctx, i);
                if (!h) die("no embeddings");
                for (int k = 0; k < n_embd; k++) sum2[k] += (double) h[k] * h[k];
                n++;
            }
        }
        fprintf(stderr, "\rhstat %ld tok ", n);
    }
    fprintf(stderr, "\n");

    ggml_context * in_ctx = nullptr;
    gguf_init_params ip = {false, &in_ctx};
    gguf_context * in = gguf_init_from_file(a.ref.c_str(), ip);
    if (!in) die("cannot read imatrix " + a.ref);
    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, in);
    for (ggml_tensor * t = ggml_get_first_tensor(in_ctx); t; t = ggml_get_next_tensor(in_ctx, t)) {
        // the context also holds the raw data blob of the file, which is not a tensor of it
        if (gguf_find_tensor(in, ggml_get_name(t)) >= 0) gguf_add_tensor(out, t);
    }
    ggml_init_params cp = {(size_t) n_embd * 4 + 64 * 1024, nullptr, false};
    ggml_context * add = ggml_init(cp);
    ggml_tensor * s = ggml_new_tensor_1d(add, GGML_TYPE_F32, n_embd);
    ggml_set_name(s, "token_embd.weight.in_sum2");
    ggml_tensor * c = ggml_new_tensor_1d(add, GGML_TYPE_F32, 1);
    ggml_set_name(c, "token_embd.weight.counts");
    for (int k = 0; k < n_embd; k++) ((float *) s->data)[k] = (float) sum2[k];
    ((float *) c->data)[0] = (float) n;
    gguf_add_tensor(out, s);
    gguf_add_tensor(out, c);
    if (!gguf_write_to_file(out, a.out.c_str(), false)) die("write failed");
    double mn = 1e30, mx = 0, mean = 0;
    for (double v : sum2) { mn = std::min(mn, v / n); mx = std::max(mx, v / n); mean += v / n / n_embd; }
    printf("{\"tokens\": %ld, \"h2_min\": %.4g, \"h2_mean\": %.4g, \"h2_max\": %.4g}\n", n, mn, mean, mx);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) die("usage: qeval ref|cmp|mc|gen ...");
    Args a;
    a.mode = argv[1];
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "-m") a.model = v;
        else if (k == "-d") a.docs = v;
        else if (k == "-o") a.out = v;
        else if (k == "-r") a.ref = v;
        else if (k == "-t") a.tasks = v;
        else if (k == "-p") a.prompts = v;
        else if (k == "-j") a.json_out = v;
        else if (k == "--max-tokens") a.max_tokens = std::stoi(v);
        else if (k == "--ctx") a.n_ctx = std::stoi(v);
        else if (k == "--chunk") a.chunk = std::stoi(v);
        else if (k == "--threads") a.threads = std::stoi(v);
        else if (k == "--parallel") a.parallel = std::stoi(v);
        else if (k == "--max-new") a.max_new = std::stoi(v);
        else if (k == "--limit") a.limit = std::stoi(v);
        else if (k == "--group") a.group = std::stoi(v);
        else if (k == "--repack") a.repack = std::stoi(v);
        else if (k == "--turn") a.turn = v;
        else if (k == "--turn-end") a.turn_end = v;
        else if (k == "--ctk") a.ctk = v;
        else if (k == "--ctv") a.ctv = v;
        else die("unknown option " + k);
    }
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    if (a.mode == "ref") return run_ref(a);
    if (a.mode == "cmp") return run_cmp(a);
    if (a.mode == "mc") return run_mc(a);
    if (a.mode == "gen") return run_gen(a);
    if (a.mode == "hstat") return run_hstat(a);
    die("unknown mode " + a.mode);
}
