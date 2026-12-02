#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-impl.h"
#include "ggml-rpc.h"
#include "ggml.h"

#include <array>
#include <cstring>

static void test_dup(const char * endpoint, const char * action) {
    const bool ordinary = std::strcmp(action, "ordinary") == 0;
    const bool fill = std::strcmp(action, "fill") == 0;
    const bool inplace = std::strcmp(action, "inplace") == 0;
    GGML_ASSERT(ordinary || fill || inplace || std::strcmp(action, "hit") == 0);

    auto backend = ggml_backend_rpc_init(endpoint, 0);
    GGML_ASSERT(backend != nullptr);
    ggml_context_ptr weights(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    auto * weight = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 8);
    ggml_set_name(weight, "dup-weight");

    ggml_backend_buffer_t buffer = nullptr;
    if (ordinary) {
        buffer = ggml_backend_alloc_ctx_tensors(weights.get(), backend);
    } else {
        const std::array<uint8_t, GGML_RPC_WEIGHT_KEY_SIZE> key{1};
        const auto status = ggml_backend_rpc_acquire_weights(backend, weights.get(), key.data(), 0, &buffer);
        GGML_ASSERT(status == (fill ? GGML_RPC_WEIGHT_UPLOAD : GGML_RPC_WEIGHT_HIT));
    }
    GGML_ASSERT(buffer != nullptr);
    const std::array<float, 8> values{1, 2, 3, 4, 5, 6, 7, 8};
    if (ordinary || fill) {
        ggml_backend_tensor_set(weight, values.data(), 0, sizeof(values));
    }
    if (fill) {
        uint64_t uploaded = 0;
        GGML_ASSERT(ggml_backend_rpc_publish_weights(buffer, &uploaded) && uploaded == sizeof(values));
    } else {
        ggml_context_ptr ctx(ggml_init({2 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4, false),
                                        nullptr, true}));
        auto * view = ggml_view_1d(ctx.get(), weight, 4, 2 * sizeof(float));
        ggml_set_name(view, "dup-weight-view");
        auto * result = inplace ? ggml_dup_inplace(ctx.get(), view) : ggml_dup(ctx.get(), view);
        ggml_set_name(result, "dup-result");
        auto * graph = ggml_new_graph_custom(ctx.get(), 4, false);
        ggml_build_forward_expand(graph, result);
        ggml_backend_buffer_t graph_buffer = nullptr;
        if (inplace) {
            GGML_ASSERT(ggml_backend_view_init(view) == GGML_STATUS_SUCCESS);
            GGML_ASSERT(ggml_backend_view_init(result) == GGML_STATUS_SUCCESS);
        } else {
            graph_buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), backend);
            GGML_ASSERT(graph_buffer != nullptr);
        }
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        std::array<float, 4> actual{};
        ggml_backend_tensor_get(result, actual.data(), 0, sizeof(actual));
        const std::array<float, 4> expected{3, 4, 5, 6};
        GGML_ASSERT(actual == expected);
        GGML_ASSERT(!inplace && "Resident output must be rejected");
        ggml_backend_buffer_free(graph_buffer);
    }
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    if (argc == 4 && std::strcmp(argv[1], "--resident-dup") == 0) {
        test_dup(argv[2], argv[3]);
        return 0;
    }
    GGML_ASSERT(argc == 3);

    const char * endpoint_a = argv[1];
    const char * endpoint_b = argv[2];

    ggml_backend_t backend_a = ggml_backend_rpc_init(endpoint_a, 0);
    ggml_backend_t backend_b = ggml_backend_rpc_init(endpoint_b, 0);
    GGML_ASSERT(backend_a != nullptr);
    GGML_ASSERT(backend_b != nullptr);

    ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead() + ggml_graph_overhead_custom(1, false),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend_a);
    GGML_ASSERT(buffer != nullptr);

    // A remote pointer allocated by server A is not meaningful to server B.
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 1, false);
    graph->nodes[0] = tensor;
    graph->n_nodes = 1;

    GGML_ASSERT(ggml_backend_graph_compute(backend_b, graph) == GGML_STATUS_SUCCESS);
    // Wait for server B to finish the graph before the script checks its log.
    size_t free_mem;
    size_t total_mem;
    ggml_backend_rpc_get_device_memory(endpoint_b, 0, &free_mem, &total_mem);
    GGML_ASSERT(total_mem > 0);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend_b);
    ggml_backend_free(backend_a);
    return 0;
}
