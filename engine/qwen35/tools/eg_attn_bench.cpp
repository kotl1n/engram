// time one flash_attn_ext node for a batch of queries (prompt processing): eg_attn_bench n_q n_kv [out.f32]
#include "ggml.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main(int argc, char ** argv) {
    const int n_q = argc > 1 ? atoi(argv[1]) : 512, n_kv = argc > 2 ? atoi(argv[2]) : 16384;
    const int DK = 256, DV = 256, nh = 16, nhk = 4;
    ggml_init_params ip = { (size_t) 3 << 30, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, DK, n_q, nh);
    ggml_tensor * k0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, DK, nhk, n_kv);
    ggml_tensor * v0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, DV, nhk, n_kv);
    ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_q);
    for (int64_t i = 0; i < ggml_nelements(q); ++i) ((float *) q->data)[i] = nd(rng);
    for (int64_t i = 0; i < ggml_nelements(k0); ++i) ((ggml_fp16_t *) k0->data)[i] = ggml_fp32_to_fp16(nd(rng));
    for (int64_t i = 0; i < ggml_nelements(v0); ++i) ((ggml_fp16_t *) v0->data)[i] = ggml_fp32_to_fp16(nd(rng));
    for (int p = 0; p < n_q; ++p) {
        for (int i = 0; i < n_kv; ++i) {
            ((ggml_fp16_t *) m->data)[(size_t) p * n_kv + i] = ggml_fp32_to_fp16(i < n_kv - (n_q - 1 - p) ? 0.0f : -INFINITY);
        }
    }
    ggml_tensor * k = ggml_permute(ctx, k0, 0, 2, 1, 3);
    ggml_tensor * v = ggml_permute(ctx, v0, 0, 2, 1, 3);
    ggml_tensor * r = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / 16, 0.0f, 0.0f);
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, r);
    double best = 1e30;
    for (int it = 0; it < 4; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        if (ggml_graph_compute_with_ctx(ctx, g, 4) != GGML_STATUS_SUCCESS) return 1;
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    printf("n_q %d n_kv %d: %.1f ms, %.1f GMAC/s\n", n_q, n_kv, 1e3 * best, (double) nh * n_q * n_kv * (DK + DV) / best / 1e9);
    if (getenv("EGB_CHECK")) {   // against the definition, in double
        double worst = 0;
        for (int p = 0; p < n_q; ++p) {
            for (int h = 0; h < nh; ++h) {
                const float * qr = (const float *) q->data + (size_t) (h * n_q + p) * DK;
                const int g = h / (nh / nhk), end = n_kv - (n_q - 1 - p);
                std::vector<double> sc(end);
                double mx = -1e300, sum = 0, out[DV] = {};
                for (int i = 0; i < end; ++i) {
                    const ggml_fp16_t * kr = (const ggml_fp16_t *) k0->data + ((size_t) i * nhk + g) * DK;
                    double d = 0;
                    for (int c = 0; c < DK; ++c) d += (double) qr[c] * ggml_fp16_to_fp32(kr[c]);
                    sc[i] = d / 16;
                    mx = std::max(mx, sc[i]);
                }
                for (int i = 0; i < end; ++i) {
                    const ggml_fp16_t * vr = (const ggml_fp16_t *) v0->data + ((size_t) i * nhk + g) * DV;
                    const double w = std::exp(sc[i] - mx);
                    sum += w;
                    for (int c = 0; c < DV; ++c) out[c] += w * ggml_fp16_to_fp32(vr[c]);
                }
                const float * got = (const float *) r->data + ((size_t) p * nh + h) * DV;
                for (int c = 0; c < DV; ++c) worst = std::max(worst, std::fabs(out[c] / sum - got[c]));
            }
        }
        printf("largest difference from the definition: %.2e\n", worst);
    }
    if (argc > 3) {
        FILE * f = fopen(argv[3], "wb");
        fwrite(r->data, 1, ggml_nbytes(r), f);
        fclose(f);
    }
    ggml_free(ctx);
    return 0;
}
