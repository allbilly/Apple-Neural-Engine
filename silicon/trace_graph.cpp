// Observe named, contiguous FP32 checkpoints after GGML has scheduled them.
#include <llama.h>
#include <ggml-backend.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static bool observe(ggml_tensor *t, bool ask, void *) {
    static const std::string suffix = std::string("-") + std::getenv("FREEANE_GRAPH_LAYER");
    const std::string name(t->name);
    if (ask) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
        if (suffix == "-all") {
            const auto sep = name.rfind('-');
            return name == "result_norm" || name == "result_output" ||
                (sep != std::string::npos && sep+1 < name.size() &&
                 name.find_first_not_of("0123456789", sep+1) == std::string::npos);
        }
        return name.size() > suffix.size() &&
               name.compare(name.size()-suffix.size(), suffix.size(), suffix) == 0;
    }
    static unsigned seq = 0;
    std::string path = std::string(std::getenv("FREEANE_LAYER_TRACE")) + "/tensor-" +
                       std::to_string(seq++);
    std::vector<unsigned char> bytes(ggml_nbytes(t));
    ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
    FILE *f = std::fopen(path.c_str(), "wbx");
    if (!f || std::fprintf(f, "%s %s\n", t->name, ggml_op_name(t->op)) < 0 ||
        std::fwrite(t->ne, sizeof(t->ne), 1, f) != 1 ||
        std::fwrite(bytes.data(), bytes.size(), 1, f) != 1 || std::fclose(f)) std::abort();
    return true;
}

extern "C" llama_context *llama_init_from_model(llama_model *model, llama_context_params params) {
    static auto next = reinterpret_cast<decltype(&llama_init_from_model)>(
        dlsym(RTLD_NEXT, "llama_init_from_model"));
    if (std::getenv("FREEANE_GRAPH_LAYER") && std::getenv("FREEANE_LAYER_TRACE")) {
        if (params.cb_eval) std::abort();
        params.cb_eval = observe;
    }
    return next(model, params);
}
