#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>

static bool check(int k, int rows, int cols, int threads, bool zero, bool extreme, bool strided = false) {
    auto * ctx = ggml_init({size_t(k) * rows / 4 + size_t(k) * cols * sizeof(float) * 2 + size_t(rows) * cols * sizeof(float) + 8 * 1024 * 1024, nullptr, false});
    auto * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_I2_S, k, rows);
    auto * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, strided ? 2 * k : k, cols);
    auto * input = strided ? ggml_view_2d(ctx, storage, k, cols, storage->nb[1], 0) : storage;
    auto * output = ggml_mul_mat(ctx, weights, input);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    auto * packed = static_cast<uint8_t *>(weights->data);
    std::memset(packed, 0, ggml_nbytes(weights));
    for (int row = 0; row < rows; ++row) {
        for (int i = 0; i < k; ++i) {
            const int code = extreme ? 2 : (row * 11 + i * 7 + i / 9) % 3;
            packed[row * k / 4 + (i / 128) * 32 + i % 32] |= uint8_t(code << (6 - 2 * ((i % 128) / 32)));
        }
    }
    const float scale = 0.5f;
    std::memcpy(packed + k * rows / 4, &scale, sizeof(scale));
    auto * x = static_cast<float *>(input->data);
    for (int col = 0; col < cols; ++col) {
        for (int i = 0; i < k; ++i) {
            x[col * input->nb[1] / sizeof(float) + i] = zero && (col == 0 || col == cols - 1) ? 0.0f : extreme ? 1.0f : float((i * 13 + i / 5 + 3 * col) % 17 - 8) * float(col + 1) / 16.0f;
        }
    }
    if (ggml_graph_compute_with_ctx(ctx, graph, threads) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        return false;
    }
    const auto * actual = static_cast<const float *>(output->data);
    for (int col = 0; col < cols; ++col) {
        float amax = 0;
        for (int i = 0; i < k; ++i) amax = std::max(amax, std::fabs(x[col * input->nb[1] / sizeof(float) + i]));
        const float act_scale = amax > 0 ? 127.0f / amax : 0.0f;
        for (int row = 0; row < rows; ++row) {
            int64_t sum = 0;
            for (int i = 0; i < k; ++i) {
                const int code = extreme ? 2 : (row * 11 + i * 7 + i / 9) % 3;
                sum += (code - 1) * int(std::round(x[col * input->nb[1] / sizeof(float) + i] * act_scale));
            }
            const float expected = act_scale ? float(sum) * scale / act_scale : 0.0f;
            if (!std::isfinite(actual[col * rows + row]) || std::fabs(actual[col * rows + row] - expected) > 1e-3f + 1e-6f * std::fabs(expected)) {
                std::fprintf(stderr, "I2_S mismatch k=%d rows=%d cols=%d threads=%d zero=%d extreme=%d col=%d row=%d actual=%g expected=%g\n", k, rows, cols, threads, zero, extreme, col, row, actual[col * rows + row], expected);
                ggml_free(ctx);
                return false;
            }
        }
    }
    ggml_free(ctx);
    return true;
}

int main() {
    if (!check(128, 16, 5, 1, false, false) ||
        !check(128, 20, 5, 3, false, false) ||
        !check(256, 20, 9, 3, true, false, true) ||
        !check(128, 16, 5, 1, true, false) ||
        !check(4096, 16, 5, 1, false, true) ||
        !check(4096, 20, 5, 3, false, true) ||
        !check(128, 65536, 5, 1, true, false) ||
        !check(128, 65536, 1, 1, false, false)) return 1;
    std::printf("I2_S GEMM and GEMV reference comparison: PASS\n");
    return 0;
}
