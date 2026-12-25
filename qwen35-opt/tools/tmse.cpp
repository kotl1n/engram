// tmse: per-tensor quantization error of GGUF files against a reference GGUF.
//
//   tmse IMATRIX.gguf REF.gguf Q1.gguf [Q2.gguf ...]  > mse.tsv
//
// For every 2-D weight it reports  sum_ij a_j (W - W_q)^2 / sum_ij a_j W^2,
// where a_j is the mean squared input activation of column j taken from the
// imatrix (a_j = 1 if the tensor has no imatrix entry, e.g. token_embd).

#include "ggml.h"
#include "gguf.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

struct Source {
    gguf_context * g = nullptr;
    ggml_context * meta = nullptr;
    const uint8_t * data = nullptr;
};

static Source open_source(const std::string & path) {
    Source s;
    gguf_init_params p = {true, &s.meta};
    s.g = gguf_init_from_file(path.c_str(), p);
    if (!s.g) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
    int fd = open(path.c_str(), O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) { perror(path.c_str()); exit(1); }
    void * m = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) { perror("mmap"); exit(1); }
    close(fd);
    s.data = (const uint8_t *) m;
    return s;
}

static const uint8_t * tensor_data(const Source & s, const char * name) {
    const int64_t i = gguf_find_tensor(s.g, name);
    if (i < 0) return nullptr;
    return s.data + gguf_get_data_offset(s.g) + gguf_get_tensor_offset(s.g, i);
}

static void row_to_float(ggml_type type, const uint8_t * src, float * dst, int64_t n) {
    if (type == GGML_TYPE_F32) { memcpy(dst, src, n * 4); return; }
    const ggml_type_traits * tt = ggml_get_type_traits(type);
    if (!tt->to_float) { fprintf(stderr, "no to_float for %s\n", ggml_type_name(type)); exit(1); }
    tt->to_float(src, dst, n);
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: tmse IMATRIX.gguf REF.gguf Q.gguf...\n"); return 1; }
    ggml_time_init();
    { ggml_init_params ip = {1 << 20, nullptr, false}; ggml_free(ggml_init(ip)); }  // init type tables

    Source im = open_source(argv[1]);
    Source ref = open_source(argv[2]);
    std::vector<Source> q;
    for (int i = 3; i < argc; i++) q.push_back(open_source(argv[i]));

    const int64_t n = gguf_get_n_tensors(ref.g);
    std::vector<std::string> lines(n);
    std::atomic<int64_t> next{0};
    auto work = [&]() {
        for (int64_t t; (t = next++) < n;) {
            const char * name = gguf_get_tensor_name(ref.g, t);
            ggml_tensor * rt = ggml_get_tensor(ref.meta, name);
            if (ggml_n_dims(rt) != 2 || ggml_nelements(rt) < 4096) continue;
            const int64_t nc = rt->ne[0], nr = ggml_nelements(rt) / nc;
            std::vector<double> a(nc, 1.0);
            std::string key = std::string(name) + ".in_sum2";
            ggml_tensor * s2 = ggml_get_tensor(im.meta, key.c_str());
            if (s2 && ggml_nelements(s2) == nc) {
                const float * p = (const float *) tensor_data(im, key.c_str());
                double mean = 0;
                for (int64_t j = 0; j < nc; j++) mean += p[j];
                mean /= nc;
                if (mean > 0) for (int64_t j = 0; j < nc; j++) a[j] = p[j] / mean;
            }
            std::vector<float> x(nc), y(nc);
            std::vector<std::vector<float>> rows_ref;
            std::string out = std::string(name) + "\t" + std::to_string(ggml_nelements(rt));
            const uint8_t * rd = tensor_data(ref, name);
            const size_t rrow = ggml_row_size(rt->type, nc);
            for (auto & s : q) {
                ggml_tensor * qt = ggml_get_tensor(s.meta, name);
                const uint8_t * qd = tensor_data(s, name);
                const size_t qrow = ggml_row_size(qt->type, nc);
                double num = 0, den = 0;
                for (int64_t r = 0; r < nr; r++) {
                    row_to_float(rt->type, rd + r * rrow, x.data(), nc);
                    row_to_float(qt->type, qd + r * qrow, y.data(), nc);
                    for (int64_t j = 0; j < nc; j++) {
                        const double d = x[j] - y[j];
                        num += a[j] * d * d;
                        den += a[j] * (double) x[j] * x[j];
                    }
                }
                char buf[128];
                snprintf(buf, sizeof(buf), "\t%s\t%zu\t%.6g", ggml_type_name(qt->type),
                         (size_t) (qrow * nr), num / den);
                out += buf;
            }
            lines[t] = out;
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < 4; i++) th.emplace_back(work);
    for (auto & x : th) x.join();
    for (auto & l : lines) if (!l.empty()) puts(l.c_str());
    return 0;
}
