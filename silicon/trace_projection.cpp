// Optional Linux LD_PRELOAD observer for shared GGML builds. Keep all
// model-derived files private. Default mode captures one projection.
#include <freeane.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>
#include <cstring>
#include <string>
#include <unordered_map>
#include <sys/socket.h>
#include <cerrno>
#ifdef FREEANE_LAYER_SCALING
#include "scaling.h"
// Use the runtime's row conversion and sequential FP32 bound calculation.
extern "C" int trace_scale(int m, int n, int k, const uint16_t *w, const float *x,
                           uint16_t *out, float *scales) {
    float bound = 1;
    for (int i=0; i<n; ++i) {
        float sum = 0;
        for (int j=0; j<k; ++j) {
            __fp16 v;
            std::memcpy(&v, w+i*k+j, 2);
            sum += std::fabs(float(v));
        }
        bound = std::max(bound, sum);
    }
    std::vector<__fp16> row(k);
    for (int i=0; i<m; ++i) {
        if (!scale_row(x+i*k, k, 32768.f/bound, row.data(), scales[i])) return 0;
        std::memcpy(out+i*k, row.data(), k*2);
    }
    return 1;
}
#endif

namespace {
std::mutex lock;
const freeane_weight * plan;
std::vector<uint16_t> weights;
int n, k;
bool captured;

struct Target {
    int n, k;
    std::vector<uint16_t> w;
};
std::vector<Target> targets;
std::unordered_map<const freeane_weight *, size_t> selected;
unsigned sequence;
freeane_device *trace_device;

void transfer(int fd, void *ptr, size_t bytes, bool sending) {
    auto *cursor = static_cast<unsigned char *>(ptr);
    while (bytes) {
        ssize_t count = sending ? send(fd, cursor, bytes, MSG_NOSIGNAL) : recv(fd, cursor, bytes, 0);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) std::abort();
        cursor += count;
        bytes -= count;
    }
}

void match(const char *dir, const freeane_weight *p, int N, int K, const uint16_t *w) {
    if (targets.empty()) {
        FILE *f = std::fopen((std::string(dir)+"/targets").c_str(), "rb");
        if (!f) std::abort();
        int dims[2];
        while (std::fread(dims, sizeof dims, 1, f)) {
            if (dims[0] < 1 || dims[0] > 16384 || dims[1] < 1 || dims[1] > 4096) std::abort();
            Target t{dims[0], dims[1], {}};
            t.w.resize(size_t(t.n)*t.k);
            if (std::fread(t.w.data(), 2, t.w.size(), f) != t.w.size()) std::abort();
            targets.push_back(std::move(t));
        }
        if (std::ferror(f) || std::fclose(f) || targets.empty()) std::abort();
    }
    selected.erase(p);
    for (size_t i = 0; i < targets.size(); ++i) {
        const auto &t = targets[i];
        if (t.n == N && t.k == K && !std::memcmp(t.w.data(), w, size_t(N)*K*2)) {
            if (!selected.emplace(p, i).second) std::abort();
        }
    }
}
}

struct llama_vocab;
extern "C" int32_t llama_tokenize(const llama_vocab *v, const char *text, int32_t length,
                                   int32_t *ids, int32_t capacity, bool special, bool parse) {
    static auto next = reinterpret_cast<decltype(&llama_tokenize)>(dlsym(RTLD_NEXT, "llama_tokenize"));
    int32_t count = next(v, text, length, ids, capacity, special, parse);
    if (count > 0 && ids && std::getenv("FREEANE_LAYER_TRACE")) {
        std::string line = "FreeANE prompt tokens:";
        for (int32_t i=0; i<count; ++i) line += " " + std::to_string(ids[i]);
        std::fprintf(stderr, "%s\n", line.c_str());
    }
    return count;
}

struct llama_sampler;
struct llama_context;
extern "C" int32_t llama_sampler_sample(llama_sampler * sampler, llama_context * ctx, int32_t idx) {
    static auto next = reinterpret_cast<decltype(&llama_sampler_sample)>(dlsym(RTLD_NEXT, "llama_sampler_sample"));
    int32_t token = next(sampler, ctx, idx);
    if (std::getenv("FREEANE_LAYER_TRACE")) {
        static auto submissions = reinterpret_cast<decltype(&freeane_submissions)>(
            dlsym(RTLD_NEXT, "freeane_submissions"));
        std::lock_guard<std::mutex> guard(lock);
        if (!trace_device || !submissions) std::abort();
        std::fprintf(stderr, "FreeANE cumulative submissions: %llu\n",
                     static_cast<unsigned long long>(submissions(trace_device)));
    }
    std::fprintf(stderr, "FreeANE sampled token: %d\n", token);
    return token;
}

extern "C" freeane_weight * freeane_prepare(freeane_device * d, int N, int K, const uint16_t * w) {
    static auto next = reinterpret_cast<decltype(&freeane_prepare)>(dlsym(RTLD_NEXT, "freeane_prepare"));
    auto p = next(d, N, K, w);
    std::lock_guard<std::mutex> guard(lock);
    const char *dir = std::getenv("FREEANE_LAYER_TRACE");
    if (p && dir) {
        trace_device = d;
        match(dir, p, N, K, w);
    }
    if (p && !captured && !plan && std::getenv("FREEANE_TRACE")) {
        n = N; k = K; plan = p;
        weights.assign(w, w + n*k);
    }
    return p;
}

extern "C" int freeane_run(const freeane_weight * p, int m, const float * x, float * y) {
    static auto next = reinterpret_cast<decltype(&freeane_run)>(dlsym(RTLD_NEXT, "freeane_run"));
    std::unique_lock<std::mutex> guard(lock);
    auto it = selected.find(p);
    const char *socket = std::getenv("FREEANE_REPLAY_FD");
    if (socket && it != selected.end()) {
        const auto &t = targets[it->second];
        int header[] = {int(it->second), m, t.n, t.k};
        int fd = std::stoi(socket);
        transfer(fd, header, sizeof header, true);
        transfer(fd, const_cast<float *>(x), sizeof(float)*m*t.k, true);
        transfer(fd, y, sizeof(float)*m*t.n, false);
        return 1;
    }
    guard.unlock();
    int ok = next(p, m, x, y);
    guard.lock();
    it = selected.find(p);
    if (ok && it != selected.end()) {
        const auto &t = targets[it->second];
        auto file = std::string(std::getenv("FREEANE_LAYER_TRACE")) + "/op-" + std::to_string(sequence++);
        FILE *f = std::fopen(file.c_str(), "wbx");
        int header[] = {int(it->second), m, t.n, t.k};
        if (!f || std::fwrite(header, sizeof header, 1, f) != 1 ||
            std::fwrite(x, 4*m*t.k, 1, f) != 1 || std::fwrite(y, 4*m*t.n, 1, f) != 1 ||
            std::fclose(f)) std::abort();
    }
    const char * path = std::getenv("FREEANE_TRACE");
    if (ok && !captured && p == plan && path) {
        FILE * f = std::fopen(path, "wbx");
        int dims[] = {m, n, k};
        if (!f || std::fwrite(dims, sizeof dims, 1, f) != 1 ||
            std::fwrite(weights.data(), 2*n*k, 1, f) != 1 ||
            std::fwrite(x, 4*m*k, 1, f) != 1 || std::fwrite(y, 4*m*n, 1, f) != 1 ||
            std::fclose(f)) std::abort();
        captured = true;
    }
    return ok;
}
