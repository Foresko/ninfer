#include "ninfer/ops/lora.h"

#include "core/device.h"
#include "ops/common/host/operands.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

inline constexpr int kPass1Threads = 256;
inline constexpr int kPass1Warps   = kPass1Threads / 32;
inline constexpr int kPass2Threads = 128;
inline constexpr int kColTile      = 8;
inline constexpr int kGridYLimit   = 65535;

[[noreturn]] void invalid(const char* message) {
    throw std::invalid_argument(std::string("lora: ") + message);
}

__device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffU, value, offset);
    return value;
}

struct DeviceLoraModule {
    LoraAdapterWeight adapters[kMaxLoraAdapters]{};
    std::uint32_t count       = 0;
    std::int32_t max_rank     = 0;
    std::int32_t in_features  = 0;
    std::int32_t out_features = 0;
};

DeviceLoraModule to_device_module(const LoraModuleSet& module) {
    DeviceLoraModule out{};
    out.count        = module.count;
    out.max_rank     = module.max_rank;
    out.in_features  = module.in_features;
    out.out_features = module.out_features;
    for (std::uint32_t i = 0; i < module.count; ++i) out.adapters[i] = module.adapters[i];
    return out;
}

__device__ __forceinline__ int resolve_adapter(int col, const DeviceLoraModule& module,
                                               const std::int32_t* flags, std::int32_t num_rows,
                                               const std::int32_t* token_rows,
                                               std::int32_t tokens_per_row, std::int32_t r_bound) {
    const int row = token_rows != nullptr ? token_rows[col] : col / tokens_per_row;
    if (row < 0 || row >= num_rows) return 0;
    const int adapter = flags[row];
    if (adapter <= 0 || static_cast<std::uint32_t>(adapter) > module.count) return 0;
    const int rank = module.adapters[adapter - 1].rank;
    if (rank <= 0 || r_bound >= rank) return 0;
    return adapter;
}

template <bool Split>
__device__ __forceinline__ __nv_bfloat16*
output_element(std::int32_t n, std::int32_t n1, std::int32_t col, __nv_bfloat16* y1,
               std::int64_t y1_stride, __nv_bfloat16* y2, std::int64_t y2_stride) {
    if constexpr (!Split) {
        return y1 + static_cast<std::int64_t>(col) * y1_stride + n;
    } else {
        if (n < n1) return y1 + static_cast<std::int64_t>(col) * y1_stride + n;
        return y2 + static_cast<std::int64_t>(col) * y2_stride + (n - n1);
    }
}

__launch_bounds__(kPass1Threads) __global__
    void lora_a_kernel(const __nv_bfloat16* __restrict__ x, std::int64_t x_col_stride,
                       float* __restrict__ h, std::int32_t max_rank, DeviceLoraModule module,
                       const std::int32_t* __restrict__ flags, std::int32_t num_rows,
                       const std::int32_t* __restrict__ token_rows, std::int32_t tokens_per_row,
                       std::int32_t cols, std::int32_t col_tiles) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= max_rank) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;

    __shared__ int sh_adapter[kColTile];
    __shared__ float sh_partial[kColTile][kPass1Warps];

    for (int tile = static_cast<int>(blockIdx.y); tile < col_tiles;
         tile += static_cast<int>(gridDim.y)) {
        const int c0  = tile * kColTile;
        const int rem = cols - c0;
        const int cnt = rem < kColTile ? rem : kColTile;

        if (static_cast<int>(threadIdx.x) < cnt) {
            sh_adapter[threadIdx.x] =
                resolve_adapter(c0 + static_cast<int>(threadIdx.x), module, flags, num_rows,
                                token_rows, tokens_per_row, r);
        }
        __syncthreads();

        bool any    = false;
        int uniform = sh_adapter[0];
        for (int j = 0; j < cnt; ++j) {
            const int ad = sh_adapter[j];
            any |= ad > 0;
            if (ad != uniform) uniform = 0;
        }

        if (any) {
            float acc[kColTile]{};
            const std::int32_t k_dim = module.in_features;
            if (uniform > 0) {
                const auto& w = module.adapters[uniform - 1];
                const auto* a_row =
                    static_cast<const __nv_bfloat16*>(w.a) + static_cast<std::int64_t>(r) * k_dim;
                for (std::int32_t k = static_cast<std::int32_t>(threadIdx.x); k < k_dim;
                     k += kPass1Threads) {
                    const float av = __bfloat162float(a_row[k]);
                    for (int j = 0; j < cnt; ++j) {
                        acc[j] +=
                            av * __bfloat162float(
                                     x[static_cast<std::int64_t>(c0 + j) * x_col_stride + k]);
                    }
                }
            } else {
                for (int j = 0; j < cnt; ++j) {
                    const int ad = sh_adapter[j];
                    if (ad <= 0) continue;
                    const auto& w     = module.adapters[ad - 1];
                    const auto* a_row = static_cast<const __nv_bfloat16*>(w.a) +
                                        static_cast<std::int64_t>(r) * k_dim;
                    const auto* x_col = x + static_cast<std::int64_t>(c0 + j) * x_col_stride;
                    float sum         = 0.0F;
                    for (std::int32_t k = static_cast<std::int32_t>(threadIdx.x); k < k_dim;
                         k += kPass1Threads) {
                        sum += __bfloat162float(a_row[k]) * __bfloat162float(x_col[k]);
                    }
                    acc[j] = sum;
                }
            }

            for (int j = 0; j < cnt; ++j) {
                const float wsum = warp_reduce_sum(acc[j]);
                if (lane == 0) sh_partial[j][warp] = wsum;
            }
            __syncthreads();

            if (warp == 0) {
                for (int j = 0; j < cnt; ++j) {
                    if (sh_adapter[j] <= 0) continue;
                    const float val   = lane < kPass1Warps ? sh_partial[j][lane] : 0.0F;
                    const float total = warp_reduce_sum(val);
                    if (lane == 0) h[static_cast<std::int64_t>(c0 + j) * max_rank + r] = total;
                }
            }
        }
        __syncthreads();
    }
}

template <bool Split>
__launch_bounds__(kPass2Threads) __global__ void lora_b_add_kernel(
    const float* __restrict__ h, std::int32_t max_rank, __nv_bfloat16* __restrict__ y1,
    std::int64_t y1_stride, __nv_bfloat16* __restrict__ y2, std::int64_t y2_stride,
    std::int32_t n1, DeviceLoraModule module, const std::int32_t* __restrict__ flags,
    std::int32_t num_rows, const std::int32_t* __restrict__ token_rows, std::int32_t tokens_per_row,
    std::int32_t cols, std::int32_t col_tiles) {
    const std::int32_t n = static_cast<std::int32_t>(blockIdx.x) * kPass2Threads +
                           static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t out_dim = module.out_features;

    __shared__ int sh_adapter[kColTile];
    __shared__ float sh_h[kColTile][kMaxLoraRank];

    for (int tile = static_cast<int>(blockIdx.y); tile < col_tiles;
         tile += static_cast<int>(gridDim.y)) {
        const int c0  = tile * kColTile;
        const int rem = cols - c0;
        const int cnt = rem < kColTile ? rem : kColTile;

        if (static_cast<int>(threadIdx.x) < cnt) {
            sh_adapter[threadIdx.x] =
                resolve_adapter(c0 + static_cast<int>(threadIdx.x), module, flags, num_rows,
                                token_rows, tokens_per_row, 0);
        }
        __syncthreads();

        int local_max_rank = 0;
        int uniform        = sh_adapter[0];
        for (int j = 0; j < cnt; ++j) {
            const int ad = sh_adapter[j];
            if (ad > 0) {
                const int rk = module.adapters[ad - 1].rank;
                if (rk > local_max_rank) local_max_rank = rk;
            }
            if (ad != uniform) uniform = 0;
        }

        if (local_max_rank > 0) {
            const int total_h = cnt * local_max_rank;
            for (int idx = static_cast<int>(threadIdx.x); idx < total_h; idx += kPass2Threads) {
                const int j  = idx / local_max_rank;
                const int r  = idx % local_max_rank;
                const int ad = sh_adapter[j];
                sh_h[j][r]   = (ad > 0 && r < module.adapters[ad - 1].rank)
                                   ? h[static_cast<std::int64_t>(c0 + j) * max_rank + r]
                                   : 0.0F;
            }
            __syncthreads();

            if (n < out_dim) {
                if (uniform > 0) {
                    const auto& w = module.adapters[uniform - 1];
                    const auto* b_col =
                        static_cast<const __nv_bfloat16*>(w.b_t) + n;
                    float acc[kColTile]{};
                    for (int r = 0; r < w.rank; ++r) {
                        const float bv =
                            __bfloat162float(b_col[static_cast<std::int64_t>(r) * out_dim]);
#pragma unroll
                        for (int j = 0; j < kColTile; ++j) {
                            if (j < cnt) acc[j] += bv * sh_h[j][r];
                        }
                    }
                    for (int j = 0; j < cnt; ++j) {
                        __nv_bfloat16* dst =
                            output_element<Split>(n, n1, c0 + j, y1, y1_stride, y2, y2_stride);
                        *dst = __float2bfloat16_rn(__bfloat162float(*dst) + w.scale * acc[j]);
                    }
                } else {
                    for (int j = 0; j < cnt; ++j) {
                        const int ad = sh_adapter[j];
                        if (ad <= 0) continue;
                        const auto& w     = module.adapters[ad - 1];
                        const auto* b_col = static_cast<const __nv_bfloat16*>(w.b_t) + n;
                        float acc         = 0.0F;
                        for (int r = 0; r < w.rank; ++r) {
                            acc += __bfloat162float(b_col[static_cast<std::int64_t>(r) * out_dim]) *
                                   sh_h[j][r];
                        }
                        __nv_bfloat16* dst =
                            output_element<Split>(n, n1, c0 + j, y1, y1_stride, y2, y2_stride);
                        *dst = __float2bfloat16_rn(__bfloat162float(*dst) + w.scale * acc);
                    }
                }
            }
        }
        __syncthreads();
    }
}

void validate_bf16_matrix(const Tensor& t, std::int32_t expected_rows, std::int32_t expected_cols,
                          Device device, const char* label) {
    common::operand::strided_tensor(t, DType::BF16, {expected_rows, expected_cols},
                                    sizeof(std::uint16_t), "lora", label, device);
    if (t.nb[0] != sizeof(std::uint16_t))
        invalid((std::string(label) + " must have unit element stride").c_str());
}

void validate_common(const Tensor& x, const LoraModuleSet& module,
                     const LoraRowSelection& selection, MemoryArena& workspace,
                     CudaExecutionView execution) {
    if (module.count > kMaxLoraAdapters) invalid("adapter count exceeds kMaxLoraAdapters");
    if (module.max_rank < 0 || module.max_rank > kMaxLoraRank)
        invalid("max_rank out of [0, kMaxLoraRank]");
    if (module.in_features <= 0 || module.out_features <= 0)
        invalid("module dimensions must be positive");
    for (std::uint32_t i = 0; i < module.count; ++i) {
        const auto& w = module.adapters[i];
        if (w.rank == 0) continue;
        if (w.rank < 0 || w.rank > module.max_rank) invalid("adapter rank exceeds module.max_rank");
        if (w.in_features != module.in_features || w.out_features != module.out_features)
            invalid("adapter dimensions differ from module dimensions");
        if (!common::operand::aligned(w.a, sizeof(std::uint16_t)) ||
            !common::operand::aligned(w.b_t, sizeof(std::uint16_t)))
            invalid("adapter weights must be non-null BF16-aligned device pointers");
        if (!std::isfinite(w.scale)) invalid("adapter scale must be finite");
    }
    const auto device = execution.device();
    if (workspace.device() != device) invalid("workspace belongs to another device");
    const std::int32_t cols = x.ne[1];
    validate_bf16_matrix(x, module.in_features, cols, device, "x");
    if (selection.flags.dtype != DType::I32 || !selection.flags.is_contiguous() ||
        selection.flags.ne[0] < 1 || selection.flags.ne[1] != 1 || selection.flags.ne[2] != 1 ||
        selection.flags.ne[3] != 1 ||
        !common::operand::aligned(selection.flags.data, alignof(std::int32_t)) ||
        selection.flags.device != device)
        invalid("flags must be a nonempty contiguous 1D I32 device tensor");
    if (selection.token_rows.data != nullptr) {
        common::operand::device(selection.token_rows.device, device, "lora", "token_rows");
        if (selection.token_rows.dtype != DType::I32 || !selection.token_rows.is_contiguous() ||
            selection.token_rows.ne[1] != 1 || selection.token_rows.ne[2] != 1 ||
            selection.token_rows.ne[3] != 1 || selection.token_rows.ne[0] < cols ||
            !common::operand::aligned(selection.token_rows.data, alignof(std::int32_t)))
            invalid("token_rows must be a contiguous I32 tensor covering every column");
    } else if (selection.tokens_per_row < 1) {
        invalid("tokens_per_row must be positive");
    }
}

void check_disjoint_y(const Tensor& y, const Tensor& x, const LoraRowSelection& selection,
                      common::operand::Range scratch, const char* label) {
    const auto y_blocks = common::operand::blocks(y, "lora");
    if (common::operand::overlaps(y_blocks, common::operand::blocks(x, "lora")))
        invalid((std::string(label) + " must not overlap x").c_str());
    if (common::operand::overlaps(y_blocks, common::operand::range(selection.flags, "lora")))
        invalid((std::string(label) + " must not overlap flags").c_str());
    if (selection.token_rows.data != nullptr &&
        common::operand::overlaps(y_blocks, common::operand::range(selection.token_rows, "lora")))
        invalid((std::string(label) + " must not overlap token_rows").c_str());
    if (common::operand::overlaps(y_blocks, scratch))
        invalid((std::string(label) + " must not overlap workspace scratch").c_str());
}

void check_disjoint_input_scratch(const Tensor& x, const LoraRowSelection& selection,
                                  common::operand::Range scratch) {
    if (common::operand::overlaps(common::operand::blocks(x, "lora"), scratch))
        invalid("x must not overlap workspace scratch");
    if (common::operand::overlaps(common::operand::range(selection.flags, "lora"), scratch))
        invalid("flags must not overlap workspace scratch");
    if (selection.token_rows.data != nullptr &&
        common::operand::overlaps(common::operand::range(selection.token_rows, "lora"), scratch))
        invalid("token_rows must not overlap workspace scratch");
}

template <bool Split>
void launch_lora(const Tensor& x, Tensor& y1, Tensor& y2, const LoraModuleSet& module,
                 const LoraRowSelection& selection, MemorySpan hidden_span,
                 CudaExecutionView execution) {
    const std::int32_t cols      = x.ne[1];
    const std::int32_t col_tiles = (cols + kColTile - 1) / kColTile;
    const unsigned grid_y        = static_cast<unsigned>(std::min(col_tiles, kGridYLimit));
    const auto* flags_ptr        = static_cast<const std::int32_t*>(selection.flags.data);
    const auto* token_rows_ptr   = selection.token_rows.data != nullptr
                                       ? static_cast<const std::int32_t*>(selection.token_rows.data)
                                       : nullptr;
    const auto num_rows          = static_cast<std::int32_t>(selection.flags.numel());
    auto* hidden_ptr             = static_cast<float*>(hidden_span.data);
    const auto stream            = execution.stream();
    const auto dev_module        = to_device_module(module);

    lora_a_kernel<<<dim3(static_cast<unsigned>(module.max_rank), grid_y), kPass1Threads, 0,
                    stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), x.nb[1] / static_cast<std::int64_t>(2),
        hidden_ptr, module.max_rank, dev_module, flags_ptr, num_rows, token_rows_ptr,
        selection.tokens_per_row, cols, col_tiles);
    CUDA_CHECK(cudaGetLastError());

    const unsigned grid_x =
        static_cast<unsigned>((module.out_features + kPass2Threads - 1) / kPass2Threads);
    lora_b_add_kernel<Split><<<dim3(grid_x, grid_y), kPass2Threads, 0, stream>>>(
        hidden_ptr, module.max_rank, static_cast<__nv_bfloat16*>(y1.data),
        y1.nb[1] / static_cast<std::int64_t>(2),
        Split ? static_cast<__nv_bfloat16*>(y2.data) : nullptr,
        Split ? y2.nb[1] / static_cast<std::int64_t>(2) : 0, Split ? y1.ne[0] : 0, dev_module,
        flags_ptr, num_rows, token_rows_ptr, selection.tokens_per_row, cols, col_tiles);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

std::size_t lora_workspace_capacity_bytes(std::int32_t max_rank, std::int32_t min_columns,
                                          std::int32_t max_columns) {
    if (max_rank < 0 || max_rank > kMaxLoraRank) invalid("max_rank out of [0, kMaxLoraRank]");
    if (min_columns <= 0 || max_columns < min_columns)
        invalid("workspace query requires positive inclusive column interval");
    if (max_rank == 0) return 0;
    return common::operand::bytes(static_cast<std::uint64_t>(max_rank) * max_columns,
                                  sizeof(float), "lora");
}

void lora_add(const Tensor& x, Tensor& y, const LoraModuleSet& module,
              const LoraRowSelection& selection, MemoryArena& workspace,
              CudaExecutionView execution) {
    if (module.count > kMaxLoraAdapters) invalid("adapter count exceeds kMaxLoraAdapters");
    if (module.max_rank < 0 || module.max_rank > kMaxLoraRank)
        invalid("max_rank out of [0, kMaxLoraRank]");
    if (module.empty() || x.ne[1] == 0) return;

    validate_common(x, module, selection, workspace, execution);
    const std::int32_t cols = x.ne[1];
    validate_bf16_matrix(y, module.out_features, cols, execution.device(), "y");

    auto scope = workspace.scope();
    const auto bytes = lora_workspace_capacity_bytes(module.max_rank, cols, cols);
    const auto scratch = workspace.alloc_bytes(bytes, 256);
    const auto scratch_range = common::operand::range(scratch.data, scratch.bytes, "lora");
    check_disjoint_input_scratch(x, selection, scratch_range);
    check_disjoint_y(y, x, selection, scratch_range, "y");

    Tensor unused;
    launch_lora<false>(x, y, unused, module, selection, scratch, execution);
}

void lora_add_split(const Tensor& x, Tensor& y_first, Tensor& y_second, const LoraModuleSet& module,
                    const LoraRowSelection& selection, MemoryArena& workspace,
                    CudaExecutionView execution) {
    if (module.count > kMaxLoraAdapters) invalid("adapter count exceeds kMaxLoraAdapters");
    if (module.max_rank < 0 || module.max_rank > kMaxLoraRank)
        invalid("max_rank out of [0, kMaxLoraRank]");
    if (module.empty() || x.ne[1] == 0) return;

    validate_common(x, module, selection, workspace, execution);
    const std::int32_t cols = x.ne[1];
    if (y_first.ne[0] <= 0 || y_second.ne[0] <= 0 ||
        static_cast<std::int64_t>(y_first.ne[0]) + y_second.ne[0] != module.out_features)
        invalid("split output dimensions must be positive and sum to module.out_features");
    validate_bf16_matrix(y_first, y_first.ne[0], cols, execution.device(), "y_first");
    validate_bf16_matrix(y_second, y_second.ne[0], cols, execution.device(), "y_second");

    auto scope               = workspace.scope();
    const auto bytes         = lora_workspace_capacity_bytes(module.max_rank, cols, cols);
    const auto scratch       = workspace.alloc_bytes(bytes, 256);
    const auto scratch_range = common::operand::range(scratch.data, scratch.bytes, "lora");
    check_disjoint_input_scratch(x, selection, scratch_range);
    check_disjoint_y(y_first, x, selection, scratch_range, "y_first");
    check_disjoint_y(y_second, x, selection, scratch_range, "y_second");
    if (common::operand::overlaps(common::operand::blocks(y_first, "lora"),
                                  common::operand::blocks(y_second, "lora")))
        invalid("y_first and y_second must not overlap");

    launch_lora<true>(x, y_first, y_second, module, selection, scratch, execution);
}

} // namespace ninfer::ops
