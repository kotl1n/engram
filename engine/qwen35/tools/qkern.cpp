// qkern: time and check one quantized mul_mat, as llama.cpp would run it.
//
//   qkern [--k 2560] [--n 4096] [--threads 4]
//
// For every weight type and batch size M: G weight-input products per second with the weights in the
// plain layout ("cpu") and in the AMX layout ("amx"), and the relative RMS error against an exact
// f32 product with the dequantized weights.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    int64_t K = 2560, N = 4096;
    int threads = 4, only_m = 0, cold = 0;
    std::string only_type;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--k") K = atoll(argv[i + 1]);
        else if (a == "--n") N = atoll(argv[i + 1]);
        else if (a == "--threads") threads = atoi(argv[i + 1]);
        else if (a == "--cold") cold = atoi(argv[i + 1]);
        else if (a == "--m") only_m = atoi(argv[i + 1]);
        else if (a == "--type") only_type = argv[i + 1];
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, threads);
    ggml_backend_dev_t dev = ggml_backend_get_device(cpu);

    ggml_backend_buffer_type_t amx = nullptr;
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    if (get_extra) {
        for (auto * p = get_extra(dev); p && *p; p++) {
            if (std::string(ggml_backend_buft_name(*p)) == "AMX") amx = *p;
        }
    }

    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> w(K * N);
    for (auto & x : w) x = 0.02f * nd(rng);

    const ggml_type types[] = { GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q6_K, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 };
    const int ms[] = { 1, 6, 12, 16, 24, 32, 64, 512 };

    printf("%-8s %-4s %4s %9s %10s %10s\n", "type", "buf", "M", "ms", "Gmac/s", "rel.err");
    for (ggml_type type : types) {
        if (!only_type.empty() && only_type != ggml_type_name(type)) continue;
        std::vector<char> q(ggml_row_size(type, K) * N);
        std::vector<float> ones(K, 1.0f);  // flat importance matrix for types that require one
        std::vector<float> imat(K * N, 1.0f);
        ggml_quantize_init(type);
        ggml_quantize_chunk(type, w.data(), q.data(), 0, N, K, imat.data());
        std::vector<float> dq(K * N);
        ggml_get_type_traits(type)->to_float(q.data(), dq.data(), K * N);

        for (int buf = 0; buf < 2; buf++) {
            if (buf == 1 && !amx) continue;
            for (int M : ms) {
                if (only_m && M != only_m) continue;
                ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
                ggml_context * wctx = ggml_init(ip);
                ggml_context * ctx  = ggml_init(ip);

                ggml_tensor * tw = ggml_new_tensor_2d(wctx, type, K, N);
                ggml_backend_buffer_t wbuf = buf == 0
                    ? ggml_backend_alloc_ctx_tensors(wctx, cpu)
                    : ggml_backend_alloc_ctx_tensors_from_buft(wctx, amx);
                ggml_backend_tensor_set(tw, q.data(), 0, ggml_nbytes(tw));

                ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                ggml_tensor * ty = ggml_mul_mat(ctx, tw, tx);
                ggml_backend_buffer_t xbuf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, ty);

                std::vector<float> x(K * M), y(N * M);
                for (auto & v : x) v = nd(rng);
                ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));

                double best = 1e9;
                double spent = 0;
                for (int r = 0; r < (cold ? 8 : 50) && (r < 3 || spent < 0.5); r++) {
                    if (cold) {   // push the weights out of the last level cache
                        static std::vector<char> junk(768u << 20, 1);
                        volatile long long sink = 0;
                        long long sum = 0;
                        #pragma omp parallel for num_threads(4) reduction(+:sum)
                        for (long i = 0; i < (long) junk.size(); i += 64) { junk[i]++; sum += junk[i]; }
                        sink = sum;
                    }
                    double t0 = now();
                    ggml_backend_graph_compute(cpu, gf);
                    double dt = now() - t0;
                    best = std::min(best, dt);
                    spent += dt;
                }
                ggml_backend_tensor_get(ty, y.data(), 0, y.size() * sizeof(float));

                // exact reference on a few outputs
                double se = 0, ss = 0;
                for (int m = 0; m < M; m += std::max(1, M / 4)) {
                    for (int64_t n = 0; n < N; n += 17) {
                        double s = 0;
                        for (int64_t k = 0; k < K; k++) s += (double) dq[n * K + k] * x[m * K + k];
                        se += (s - y[m * N + n]) * (s - y[m * N + n]);
                        ss += s * s;
                    }
                }
                printf("%-8s %-4s %4d %9.3f %10.1f %10.2e\n", ggml_type_name(type), buf ? "amx" : "cpu", M,
                       1e3 * best, 1e-9 * K * N * M / best, std::sqrt(se / ss));
                fflush(stdout);

                ggml_backend_buffer_free(xbuf);
                ggml_backend_buffer_free(wbuf);
                ggml_free(ctx);
                ggml_free(wctx);
            }
        }
    }
    ggml_backend_free(cpu);
    return 0;
}
