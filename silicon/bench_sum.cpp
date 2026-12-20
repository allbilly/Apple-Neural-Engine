// Read four FP32 rows from stdin. Time prepared GGML graph execution.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-freeane.h"
#include <cassert>
#include <chrono>
#include <cstdio>

int main() {
    float input[4*1024], result[4];
    assert(fread(input, sizeof(input), 1, stdin) == 1);
    auto cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 1);
    auto ane = ggml_backend_dev_init(ggml_backend_reg_dev_get(ggml_backend_freeane_reg(), 0), nullptr);
    assert(cpu && ane);
    ggml_backend_t devices[] = {cpu, ane};
    for (auto dev : devices) {
        auto ctx = ggml_init({1 << 20, nullptr, true});
        auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 4);
        auto y = ggml_sum_rows(ctx, x);
        assert(ggml_backend_supports_op(dev, y));
        auto graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        auto buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
        assert(buf);
        ggml_backend_tensor_set(x, input, 0, sizeof(input));
        for (int i=0; i<20; i++) {
            using namespace std::chrono;
            auto start = steady_clock::now();
            assert(ggml_backend_graph_compute(dev, graph) == GGML_STATUS_SUCCESS);
            auto ns = duration_cast<nanoseconds>(steady_clock::now()-start).count();
            ggml_backend_tensor_get(y, result, 0, sizeof(result));
            printf("%s %lld", dev == cpu ? "cpu" : "projection", (long long)ns);
            for (float value : result) printf(" %.9g", value);
            puts("");
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(ane);
    ggml_backend_free(cpu);
}
