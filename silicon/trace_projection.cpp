// Optional Linux LD_PRELOAD observer for shared GGML builds. Captures only
// the first successful projection. Keep these model-derived files private.
#include <freeane.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace {
std::mutex lock;
const freeane_weight * plan;
std::vector<uint16_t> weights;
int n, k;
bool captured;
}

struct llama_sampler;
struct llama_context;
extern "C" int32_t llama_sampler_sample(llama_sampler * sampler, llama_context * ctx, int32_t idx) {
    static auto next = reinterpret_cast<decltype(&llama_sampler_sample)>(dlsym(RTLD_NEXT, "llama_sampler_sample"));
    int32_t token = next(sampler, ctx, idx);
    std::fprintf(stderr, "FreeANE sampled token: %d\n", token);
    return token;
}

extern "C" freeane_weight * freeane_prepare(freeane_device * d, int N, int K, const uint16_t * w) {
    static auto next = reinterpret_cast<decltype(&freeane_prepare)>(dlsym(RTLD_NEXT, "freeane_prepare"));
    auto p = next(d, N, K, w);
    std::lock_guard<std::mutex> guard(lock);
    if (p && !captured && !plan && std::getenv("FREEANE_TRACE")) {
        n = N; k = K; plan = p;
        weights.assign(w, w + n*k);
    }
    return p;
}

extern "C" int freeane_run(const freeane_weight * p, int m, const float * x, float * y) {
    static auto next = reinterpret_cast<decltype(&freeane_run)>(dlsym(RTLD_NEXT, "freeane_run"));
    int ok = next(p, m, x, y);
    std::lock_guard<std::mutex> guard(lock);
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
