// Exercise the real scheduler. Exact one-hot products isolate CPU fallback.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-freeane.h"
#include <cassert>
#include <cstdio>
#include <vector>

static std::vector<float> run(ggml_backend_t cpu, ggml_backend_t ane, int width) {
    constexpr int n = 256, m = 3;
    auto * ctx = ggml_init({1 << 20, nullptr, true});
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, n);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, m);
    ggml_set_input(x);
    ggml_set_input(w);
    auto * mm = ggml_mul_mat(ctx, w, x);
    auto * v = width == n ? mm : ggml_view_2d(ctx, mm, width, m, mm->nb[1], sizeof(float));
    ggml_tensor * outputs[] = {ggml_sum_rows(ctx, v), ggml_norm(ctx, v, 1e-5f),
                                ggml_rms_norm(ctx, v, 1e-6f), ggml_add(ctx, v, v)};
    auto * graph = ggml_new_graph(ctx);
    for (auto * t : outputs) {
        ggml_set_output(t);
        ggml_build_forward_expand(graph, t);
    }
    ggml_backend_t backends[] = {ane, cpu};
    auto sched = ggml_backend_sched_new(backends + !ane, nullptr, ane ? 2 : 1,
                                        GGML_DEFAULT_GRAPH_SIZE, false, true);
    if (ane) {
        assert(ggml_backend_supports_op(ane, mm));
        ggml_backend_sched_set_tensor_backend(sched, mm, ane);
    }
    assert(ggml_backend_sched_alloc_graph(sched, graph));
    std::vector<ggml_fp16_t> weights(n*n);
    std::vector<float> input(n*m), result;
    for (int i = 0; i < n; ++i) weights[i*n+i] = ggml_fp32_to_fp16(1);
    // Avoid the pinned runtime's exact 32768 scaling boundary.
    for (int i = 0; i < n*m; ++i) input[i] = (i%15 - 7)*0.125f;
    ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    assert(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
    assert(ggml_backend_sched_get_tensor_backend(sched, mm) == (ane ? ane : cpu));
    for (auto * t : outputs) {
        assert(!ane || !ggml_backend_supports_op(ane, t));
        assert(ggml_backend_sched_get_tensor_backend(sched, t) == cpu);
        auto offset = result.size();
        result.resize(offset + ggml_nelements(t));
        ggml_backend_tensor_get(t, result.data()+offset, 0, ggml_nbytes(t));
    }
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    return result;
}

int main() {
    auto cpu = ggml_backend_cpu_init();
    auto ane = ggml_backend_dev_init(ggml_backend_reg_dev_get(ggml_backend_freeane_reg(), 0), nullptr);
    assert(cpu && ane);
    for (int width : {256, 193, 31}) {
        auto ref = run(cpu, nullptr, width);
        auto mixed = run(cpu, ane, width);
        assert(ref == mixed);
        printf("CPU fallback width=%d: %zu values match\n", width, ref.size());
    }
    ggml_backend_free(ane);
    ggml_backend_free(cpu);
}
