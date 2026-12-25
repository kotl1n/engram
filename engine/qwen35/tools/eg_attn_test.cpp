// eg_attn_test: flash_attn_ext for one query token, stock code against EG_ATTN, on random data.
//   eg_attn_test out.f32      writes the outputs of all cases; run with EG_ATTN=0 and =1 and compare
//   eg_attn_test a.f32 b.f32  compare two such files
#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct Case { int n_kv, n_valid, n_head, n_kv_head, holes, f16, n_q; };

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
        double err = 0, ref = 0, worst = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            err += (double) (a[i] - b[i]) * (a[i] - b[i]);
            ref += (double) a[i] * a[i];
            worst = std::max(worst, (double) std::fabs(a[i] - b[i]));
        }
        printf("%zu values: relative RMS difference %.2e, largest difference %.2e\n", a.size(), std::sqrt(err / ref), worst);
        return 0;
    }
    const Case cases[] = {
        {  256,  100, 16, 4, 0, 1,  1 }, {  256,  256, 16, 4, 0, 1,  1 }, {  768,  577, 16, 4, 5, 1,  1 }, { 4096, 4000, 16, 4, 0, 1,  1 },
        { 4096, 4096, 16, 4, 7, 1,  1 }, { 9984, 9901, 16, 4, 0, 1,  1 }, {  512,  300,  8, 8, 0, 1,  1 }, {  512,  300, 12, 2, 3, 1,  1 },
        { 1024,  999, 16, 4, 0, 0,  1 }, {33024,33000, 16, 4, 0, 1,  1 }, {  256,  130, 16, 4, 0, 1,  4 }, {  768,  705, 16, 4, 5, 1,  7 },
        { 9984, 9901, 16, 4, 0, 1,  7 }, {  512,  450,  8, 8, 0, 1, 16 }, { 4096, 4000, 16, 4, 0, 1, 32 },
    };
    const int DK = 256, DV = 256;
    FILE * out = fopen(argv[1], "wb");
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (const Case & c : cases) {
        ggml_init_params ip = { (size_t) 1 << 30, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        const ggml_type kvt = c.f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, DK, c.n_q, c.n_head);
        ggml_tensor * k = ggml_new_tensor_3d(ctx, kvt, DK, c.n_kv, c.n_kv_head);
        ggml_tensor * v = ggml_new_tensor_3d(ctx, kvt, DV, c.n_kv, c.n_kv_head);
        ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.n_kv, c.n_q);
        // the KV cache is stored cell by cell (all heads of one cell together), as llama.cpp does
        k = ggml_permute(ctx, ggml_reshape_3d(ctx, k, DK, c.n_kv_head, c.n_kv), 0, 2, 1, 3);
        v = ggml_permute(ctx, ggml_reshape_3d(ctx, v, DV, c.n_kv_head, c.n_kv), 0, 2, 1, 3);
        for (ggml_tensor * t : { q, k, v }) {
            ggml_tensor * base = t->view_src ? t->view_src : t;
            if (base->view_src) base = base->view_src;
            const int64_t n = ggml_nelements(base);
            for (int64_t i = 0; i < n; ++i) {
                if (base->type == GGML_TYPE_F16) ((ggml_fp16_t *) base->data)[i] = ggml_fp32_to_fp16(nd(rng));
                else ((float *) base->data)[i] = nd(rng);
            }
        }
        // cells the last position sees, in order: kvsel counts sinks and window over these
        std::vector<int> seen(c.n_kv, -1);
        int n_seen = 0;
        for (int i = 0; i < c.n_valid; ++i) {
            if (!(c.holes && (i % c.holes == 1 || i / 64 == 2))) seen[i] = n_seen++;
        }
        const int n_blk = (n_seen + 63) / 64;
        for (int p = 0; p < c.n_q; ++p) {
            const int end = c.n_valid - (c.n_q - 1 - p);   // causal: position p sees the cells before its own
            for (int i = 0; i < c.n_kv; ++i) {
                const char * ew = getenv("EGT_WINDOW");   // hide what EG_KVSEL="W,0,1" would skip
                const bool skipped = ew && c.n_q <= 8 && n_blk > 1 + atoi(ew) && seen[i] >= 64 && seen[i] < (n_blk - atoi(ew)) * 64;
                const bool hidden = skipped || i >= end || seen[i] < 0;
                ((ggml_fp16_t *) m->data)[p * c.n_kv + i] = ggml_fp32_to_fp16(hidden ? -INFINITY : 0.0f);
            }
        }
        ggml_tensor * r = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / 16, 0.0f, 0.0f);
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, r);
        if (ggml_graph_compute_with_ctx(ctx, g, 4) != GGML_STATUS_SUCCESS) return 1;
        fwrite(r->data, 1, ggml_nbytes(r), out);
        ggml_free(ctx);
    }
    fclose(out);
    return 0;
}
