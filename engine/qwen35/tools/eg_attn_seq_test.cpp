// eg_attn_seq_test: flash_attn_ext on a KV cache shared by several sequences.
// Every case is computed twice: (a) on the shared cache, where position p sees only the cells of its
// sequence (dense mask, or per sequence cell lists as kv_rows), and (b) on a compact cache that holds
// nothing but those cells, i.e. the single sequence case.  With the same EG_KVSEL both must agree.
//   eg_attn_seq_test [ref.f32]     optionally writes the outputs of (b)
//   eg_attn_seq_test a.f32 b.f32   compares two such files
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

enum Layout { ROBIN, RANDOM_HOLES, SEGMENTS, PREFIX, SINGLE };
struct Case { const char * name; Layout layout; int n_cells, n_seq, n_q; bool draft; bool rows; };

static const int DK = 256, DV = 256, N_HEAD = 16, N_KV = 4;

// q: [slice][pos][head] rows of DK; k, v: cells x N_KV x DK; mask: [slice][pos][col]; rows: [slice][col]
static std::vector<float> run(const std::vector<float> & q, const std::vector<ggml_fp16_t> & k, const std::vector<ggml_fp16_t> & v,
                              const std::vector<float> & mask, const std::vector<int32_t> & rows,
                              int n_cells, int n_cols, int n_pos, int n_slice, double * ms) {
    ggml_init_params ip = { (size_t) 1 << 29, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, n_pos, N_HEAD, n_slice);
    ggml_tensor * tk = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, DK, N_KV, n_cells);
    ggml_tensor * tv = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, DV, N_KV, n_cells);
    ggml_tensor * tm = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_cols, n_pos, 1, n_slice);
    ggml_tensor * tr = rows.empty() ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_cols, n_slice);
    memcpy(tq->data, q.data(), ggml_nbytes(tq));
    memcpy(tk->data, k.data(), ggml_nbytes(tk));
    memcpy(tv->data, v.data(), ggml_nbytes(tv));
    for (size_t i = 0; i < mask.size(); ++i) ((ggml_fp16_t *) tm->data)[i] = ggml_fp32_to_fp16(mask[i]);
    if (tr) memcpy(tr->data, rows.data(), ggml_nbytes(tr));
    ggml_tensor * pk = ggml_permute(ctx, tk, 0, 2, 1, 3);
    ggml_tensor * pv = ggml_permute(ctx, tv, 0, 2, 1, 3);
    ggml_tensor * r = tr ? ggml_flash_attn_ext_rows(ctx, tq, pk, pv, tm, tr, 1.0f / 16, 0.0f, 0.0f)
                         : ggml_flash_attn_ext(ctx, tq, pk, pv, tm, 1.0f / 16, 0.0f, 0.0f);
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, r);
    const int n_rep = ms ? 12 : 1;
    for (int i = 0; i < n_rep; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        if (ggml_graph_compute_with_ctx(ctx, g, getenv("EGT_THREADS") ? atoi(getenv("EGT_THREADS")) : 4) != GGML_STATUS_SUCCESS) exit(1);
        const double d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ms && (i == 1 || d < *ms)) *ms = d;
    }
    std::vector<float> out((float *) r->data, (float *) r->data + ggml_nelements(r));
    ggml_free(ctx);
    return out;
}

int main(int argc, char ** argv) {
    if (argc == 3) {
        std::vector<float> a, b;
        for (int i = 1; i <= 2; ++i) {
            FILE * f = fopen(argv[i], "rb");
            float x;
            while (fread(&x, 4, 1, f) == 1) (i == 1 ? a : b).push_back(x);
            fclose(f);
        }
        if (a.size() != b.size()) { printf("sizes differ %zu %zu\n", a.size(), b.size()); return 1; }
        double worst = 0;
        for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, (double) std::fabs(a[i] - b[i]));
        printf("%zu values: largest difference %.2e\n", a.size(), worst);
        return 0;
    }
    const Case cases[] = {
        { "single sequence (control)",        SINGLE,       4000, 1, 1, false, false },
        { "single sequence, draft of 4",      SINGLE,       4000, 1, 4, true,  false },
        { "4 seqs interleaved",               ROBIN,        4096, 4, 1, false, false },
        { "4 seqs interleaved, draft of 4",   ROBIN,        4096, 4, 4, true,  false },
        { "4 seqs interleaved, batch of 4",   ROBIN,        4096, 4, 4, false, false },
        { "2 seqs random order + holes",      RANDOM_HOLES, 3000, 2, 2, false, false },
        { "4 seqs, one segment each",         SEGMENTS,     4096, 4, 4, false, false },
        { "4 seqs, shared prefix of 300",     PREFIX,       4096, 4, 4, false, false },
        { "kv_rows: single sequence",         SINGLE,       4000, 1, 1, false, true  },
        { "kv_rows: 4 seqs interleaved",      ROBIN,        4096, 4, 1, false, true  },
        { "kv_rows: 4 slices of 1 token",     ROBIN,        4096, 4, 4, false, true  },
        { "kv_rows: 4 slices, shared prefix", PREFIX,       4096, 4, 4, false, true  },
        { "kv_rows: 4 slices, segments",      SEGMENTS,     4096, 4, 4, false, true  },
    };
    FILE * fref = argc == 2 ? fopen(argv[1], "wb") : nullptr;
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int bad = 0;
    for (const Case & c : cases) {
        const int n = c.n_cells;
        std::vector<std::vector<char>> in(c.n_seq, std::vector<char>(n, 0));
        for (int i = 0; i < n; ++i) {
            if (c.layout == SINGLE)       in[0][i] = 1;
            if (c.layout == ROBIN)        in[i % c.n_seq][i] = 1;
            if (c.layout == RANDOM_HOLES) { const int s = rng() % (c.n_seq + 1); if (s < c.n_seq) in[s][i] = 1; }
            if (c.layout == SEGMENTS)     in[i / (n / c.n_seq)][i] = 1;
            if (c.layout == PREFIX)       { if (i < 300) for (auto & s : in) s[i] = 1; else in[i % c.n_seq][i] = 1; }
        }
        std::vector<ggml_fp16_t> k((size_t) n * N_KV * DK), v(k.size());
        for (auto & x : k) x = ggml_fp32_to_fp16(nd(rng));
        for (auto & x : v) x = ggml_fp32_to_fp16(nd(rng));

        // which sequence and how many of its newest cells are hidden (future tokens), per position
        std::vector<int> seq_of(c.n_q), hide(c.n_q);
        for (int p = 0; p < c.n_q; ++p) {
            seq_of[p] = c.draft ? std::min(2, c.n_seq - 1) : (c.n_q == 1 ? std::min(2, c.n_seq - 1) : p % c.n_seq);
            hide[p]   = c.draft ? c.n_q - 1 - p : 0;
        }
        const int n_slice = c.rows && !c.draft ? c.n_q : 1;
        const int n_pos   = c.n_q / n_slice;
        std::vector<float> q((size_t) n_slice * N_HEAD * n_pos * DK);
        for (auto & x : q) x = nd(rng);
        // tensor layout is q[DK, pos, head, slice]
        auto q_at = [&](int p, int h) { return q.data() + (size_t) (((p / n_pos) * N_HEAD + h) * n_pos + p % n_pos) * DK; };

        std::vector<std::vector<int>> vis(c.n_q);
        for (int p = 0; p < c.n_q; ++p) {
            for (int i = 0; i < n; ++i) if (in[seq_of[p]][i]) vis[p].push_back(i);
            vis[p].resize(vis[p].size() - hide[p]);
        }

        int n_cols = n;
        std::vector<int32_t> rows;
        std::vector<float> mask;
        if (c.rows) {
            n_cols = 0;
            std::vector<std::vector<int>> lists(n_slice);
            for (int s = 0; s < n_slice; ++s) {
                for (int i = 0; i < n; ++i) if (in[seq_of[s * n_pos]][i]) lists[s].push_back(i);
                n_cols = std::max(n_cols, (int) lists[s].size());
            }
            n_cols = (n_cols + 255) / 256 * 256;
            rows.assign((size_t) n_cols * n_slice, -1);
            mask.assign((size_t) n_cols * c.n_q, -INFINITY);
            for (int s = 0; s < n_slice; ++s) {
                std::copy(lists[s].begin(), lists[s].end(), rows.begin() + (size_t) s * n_cols);
                for (int p = s * n_pos; p < (s + 1) * n_pos; ++p) {
                    std::fill_n(mask.begin() + (size_t) p * n_cols, vis[p].size(), 0.0f);
                }
            }
        } else {
            mask.assign((size_t) n_cols * c.n_q, -INFINITY);
            for (int p = 0; p < c.n_q; ++p) for (int i : vis[p]) mask[(size_t) p * n_cols + i] = 0.0f;
        }
        double ms = 0;
        const std::vector<float> got = run(q, k, v, mask, rows, n, n_cols, n_pos, n_slice, &ms);

        // reference: per sequence, a cache with its cells only
        double err = 0, ref = 0;
        for (int s = 0; s < c.n_seq; ++s) {
            std::vector<int> ps;
            for (int p = 0; p < c.n_q; ++p) if (seq_of[p] == s) ps.push_back(p);
            if (ps.empty()) continue;
            std::vector<int> cells;
            for (int i = 0; i < n; ++i) if (in[s][i]) cells.push_back(i);
            const int m = (int) cells.size(), np = (int) ps.size();
            std::vector<ggml_fp16_t> ck((size_t) m * N_KV * DK), cv(ck.size());
            for (int i = 0; i < m; ++i) {
                memcpy(&ck[(size_t) i * N_KV * DK], &k[(size_t) cells[i] * N_KV * DK], N_KV * DK * 2);
                memcpy(&cv[(size_t) i * N_KV * DK], &v[(size_t) cells[i] * N_KV * DK], N_KV * DK * 2);
            }
            std::vector<float> cq((size_t) N_HEAD * np * DK), cm((size_t) m * np, -INFINITY);
            for (int j = 0; j < np; ++j) {
                for (int h = 0; h < N_HEAD; ++h) memcpy(&cq[(size_t) (h * np + j) * DK], q_at(ps[j], h), DK * 4);
                std::fill_n(cm.begin() + (size_t) j * m, vis[ps[j]].size(), 0.0f);
            }
            const std::vector<float> want = run(cq, ck, cv, cm, {}, m, m, np, 1, nullptr);
            if (fref) fwrite(want.data(), 4, want.size(), fref);
            for (int j = 0; j < np; ++j) {
                const int p = ps[j];
                for (int h = 0; h < N_HEAD; ++h) {
                    // out[DV, head, pos, slice]
                    const float * a = got.data()  + (size_t) (((p / n_pos) * n_pos + p % n_pos) * N_HEAD + h) * DV;
                    const float * b = want.data() + (size_t) (j * N_HEAD + h) * DV;
                    for (int d = 0; d < DV; ++d) { err += (double) (a[d] - b[d]) * (a[d] - b[d]); ref += (double) b[d] * b[d]; }
                }
            }
        }
        const double rel = std::sqrt(err / ref);
        bad += !(rel < 1e-5);
        printf("%-36s relative RMS %.2e  %-4s  %7.3f ms\n", c.name, rel, rel < 1e-5 ? "ok" : "DIFF", ms);
    }
    if (fref) fclose(fref);
    printf("%d case(s) differ\n", bad);
    return 0;
}
