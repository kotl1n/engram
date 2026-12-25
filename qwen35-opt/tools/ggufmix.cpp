// ggufmix: assemble a GGUF from tensors of several GGUF files of the same model.
//
//   ggufmix OUT.gguf BASE.gguf [MAP.txt]
//
// MAP.txt: one "tensor_name source.gguf" pair per line. Every tensor not listed is
// taken from BASE.gguf; all metadata comes from BASE.gguf. If the environment variable
// GGUFMIX_ONLY is set to a tensor name, only that tensor is written (with the metadata),
// which makes single-tensor re-quantization with llama-quantize cheap. Used to build mixed
// precision models out of pre-quantized uniform ones without re-quantizing.

#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

struct Source {
    gguf_context * g = nullptr;
    ggml_context * meta = nullptr;
    const uint8_t * data = nullptr;
    size_t size = 0;
};

static Source open_source(const std::string & path) {
    Source s;
    gguf_init_params p = {/*no_alloc=*/true, /*ctx=*/&s.meta};
    s.g = gguf_init_from_file(path.c_str(), p);
    if (!s.g) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
    int fd = open(path.c_str(), O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) { perror(path.c_str()); exit(1); }
    s.size = st.st_size;
    void * m = mmap(nullptr, s.size, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) { perror("mmap"); exit(1); }
    close(fd);
    s.data = (const uint8_t *) m;
    return s;
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: ggufmix OUT.gguf BASE.gguf [MAP.txt]\n"); return 1; }
    std::map<std::string, std::string> map;
    if (argc > 3) {
        std::ifstream f(argv[3]);
        if (!f) { fprintf(stderr, "cannot open %s\n", argv[3]); return 1; }
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream is(line);
            std::string name, src;
            if (is >> name >> src) map[name] = src;
        }
    }
    std::map<std::string, Source> sources;
    sources[argv[2]] = open_source(argv[2]);
    for (auto & kv : map) {
        if (!sources.count(kv.second)) sources[kv.second] = open_source(kv.second);
    }
    const Source & base = sources[argv[2]];

    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, base.g);
    const int64_t n = gguf_get_n_tensors(base.g);
    size_t used = 0;
    const char * only = getenv("GGUFMIX_ONLY");
    for (int64_t i = 0; i < n; i++) {
        const char * name = gguf_get_tensor_name(base.g, i);
        if (only && strcmp(only, name) != 0) continue;
        auto it = map.find(name);
        const Source & s = it == map.end() ? base : sources[it->second];
        const int64_t j = gguf_find_tensor(s.g, name);
        if (j < 0) { fprintf(stderr, "tensor %s missing in source\n", name); return 1; }
        ggml_tensor * t = ggml_get_tensor(s.meta, name);
        gguf_add_tensor(out, t);
        const uint8_t * p = s.data + gguf_get_data_offset(s.g) + gguf_get_tensor_offset(s.g, j);
        gguf_set_tensor_data(out, name, p);
        used += it != map.end();
    }
    for (auto & kv : map) {
        if (gguf_find_tensor(base.g, kv.first.c_str()) < 0) {
            fprintf(stderr, "map names unknown tensor %s\n", kv.first.c_str());
            return 1;
        }
    }
    if (!gguf_write_to_file(out, argv[1], false)) { fprintf(stderr, "write failed\n"); return 1; }
    printf("%s: %lld tensors, %zu overridden\n", argv[1], (long long) gguf_get_n_tensors(out), used);
    return 0;
}
