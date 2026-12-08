#include "ninfer/ops/residual_projection.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

inline constexpr int kBlock = 256;
inline constexpr int kWarps = kBlock / 32;

__device__ __forceinline__ float warp_total(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffU, value, offset);
    return value;
}

// One block per column. The row test is uniform across the block, so the early return
// happens before any barrier. The reduction order is fixed, so results are deterministic.
template <int Rank>
__launch_bounds__(kBlock) __global__
    void residual_projection_kernel(__nv_bfloat16* x, const float* basis, int hidden,
                                    float strength, const int* flags, int rows,
                                    const int* token_rows, int tokens_per_row) {
    const int column = blockIdx.x;
    const int row    = token_rows != nullptr ? token_rows[column] : column / tokens_per_row;
    if (row < 0 || row >= rows || flags[row] == 0) return;
    __nv_bfloat16* values = x + static_cast<std::int64_t>(column) * hidden;

    float dot[Rank];
#pragma unroll
    for (int r = 0; r < Rank; ++r) dot[r] = 0.0F;
    for (int i = threadIdx.x; i < hidden; i += kBlock) {
        const float v = __bfloat162float(values[i]);
#pragma unroll
        for (int r = 0; r < Rank; ++r) dot[r] += v * basis[r * hidden + i];
    }

    __shared__ float partial[Rank][kWarps];
    __shared__ float coefficient[Rank];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int r = 0; r < Rank; ++r) {
        const float sum = warp_total(dot[r]);
        if (lane == 0) partial[r][warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int r = 0; r < Rank; ++r) {
            const float sum = warp_total(lane < kWarps ? partial[r][lane] : 0.0F);
            if (lane == 0) coefficient[r] = strength * sum;
        }
    }
    __syncthreads();

    float scale[Rank];
#pragma unroll
    for (int r = 0; r < Rank; ++r) scale[r] = coefficient[r];
    for (int i = threadIdx.x; i < hidden; i += kBlock) {
        float delta = 0.0F;
#pragma unroll
        for (int r = 0; r < Rank; ++r) delta += scale[r] * basis[r * hidden + i];
        values[i] = __float2bfloat16_rn(__bfloat162float(values[i]) - delta);
    }
}

template <int Rank>
void launch(Tensor& x, const Tensor& basis, float strength, const ResidualProjectionRows& rows,
            cudaStream_t stream) {
    const int hidden  = x.ne[0];
    const int columns = x.ne[1];
    residual_projection_kernel<Rank><<<columns, kBlock, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x.data), static_cast<const float*>(basis.data), hidden,
        strength, static_cast<const int*>(rows.flags.data),
        static_cast<int>(rows.flags.numel()),
        rows.token_rows.data != nullptr ? static_cast<const int*>(rows.token_rows.data) : nullptr,
        rows.tokens_per_row);
    CUDA_CHECK(cudaGetLastError());
}

[[noreturn]] void invalid(const char* message) {
    throw std::invalid_argument(std::string("residual_projection: ") + message);
}

} // namespace

void residual_projection(Tensor& x, const Tensor& basis, float strength,
                         const ResidualProjectionRows& rows, CudaExecutionView execution) {
    if (x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[2] != 1 || x.ne[3] != 1)
        invalid("x must be a contiguous BF16 [hidden, columns] tensor");
    if (x.ne[1] == 0) return;
    if (x.data == nullptr || x.ne[0] < 1 || x.ne[1] < 0) invalid("x is empty or unbound");
    if (basis.dtype != DType::FP32 || !basis.is_contiguous() || basis.ne[0] != x.ne[0] ||
        basis.ne[1] < 1 || basis.ne[1] > 4 || basis.ne[2] != 1 || basis.ne[3] != 1 ||
        basis.data == nullptr)
        invalid("basis must be a contiguous FP32 [hidden, rank] tensor with rank 1..4");
    if (rows.flags.dtype != DType::I32 || !rows.flags.is_contiguous() ||
        rows.flags.numel() < 1 || rows.flags.data == nullptr)
        invalid("flags must be a nonempty contiguous I32 tensor");
    if (rows.token_rows.data != nullptr &&
        (rows.token_rows.dtype != DType::I32 || !rows.token_rows.is_contiguous() ||
         rows.token_rows.numel() < x.ne[1]))
        invalid("token_rows must be a contiguous I32 tensor covering every column");
    if (rows.token_rows.data == nullptr && rows.tokens_per_row < 1)
        invalid("tokens_per_row must be positive");
    const auto device = execution.device();
    if (x.device != device || basis.device != device || rows.flags.device != device ||
        (rows.token_rows.data != nullptr && rows.token_rows.device != device))
        invalid("operands must belong to the execution device");
    const auto stream = execution.stream();
    switch (basis.ne[1]) {
    case 1:
        launch<1>(x, basis, strength, rows, stream);
        break;
    case 2:
        launch<2>(x, basis, strength, rows, stream);
        break;
    case 3:
        launch<3>(x, basis, strength, rows, stream);
        break;
    default:
        launch<4>(x, basis, strength, rows, stream);
        break;
    }
}

} // namespace ninfer::ops
