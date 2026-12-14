#include "ninfer/ops/scaled_add.h"

#include "core/device.h"
#include "ops/common/host/operands.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

inline constexpr int kThreads    = 256;
inline constexpr int kGridYLimit = 65535;

[[noreturn]] void invalid(const char* message) {
    throw std::invalid_argument(std::string("scaled_add: ") + message);
}

__launch_bounds__(kThreads) __global__
    void scaled_add_kernel(__nv_bfloat16* __restrict__ y, std::int64_t y_col_stride,
                           const __nv_bfloat16* __restrict__ x, std::int64_t x_col_stride,
                           const float* __restrict__ scale, std::int32_t dim, std::int32_t cols) {
    const std::int32_t i =
        static_cast<std::int32_t>(blockIdx.x) * kThreads + static_cast<std::int32_t>(threadIdx.x);
    if (i >= dim) return;
    for (std::int32_t col = static_cast<std::int32_t>(blockIdx.y); col < cols;
         col += static_cast<std::int32_t>(gridDim.y)) {
        const float s = scale[col];
        if (s == 0.0F) continue;
        __nv_bfloat16* dst = y + static_cast<std::int64_t>(col) * y_col_stride + i;
        const float xv     = __bfloat162float(x[static_cast<std::int64_t>(col) * x_col_stride + i]);
        *dst               = __float2bfloat16_rn(__bfloat162float(*dst) + s * xv);
    }
}

} // namespace

void scaled_add(Tensor& y, const Tensor& x, const Tensor& scale, CudaExecutionView execution) {
    if (y.dtype != DType::BF16 || x.dtype != DType::BF16 || y.ne[2] != 1 || y.ne[3] != 1 ||
        x.ne[2] != 1 || x.ne[3] != 1)
        invalid("x and y must be 2D BF16 [dim, cols] tensors");
    if (y.ne[0] < 0 || y.ne[1] < 0 || x.ne[0] != y.ne[0] || x.ne[1] != y.ne[1])
        invalid("x and y dimensions must match and be nonnegative");
    const std::int32_t dim  = y.ne[0];
    const std::int32_t cols = y.ne[1];
    if (dim == 0 || cols == 0) return;

    const auto device = execution.device();
    common::operand::strided_tensor(y, DType::BF16, {dim, cols}, sizeof(std::uint16_t),
                                    "scaled_add", "y", device);
    common::operand::strided_tensor(x, DType::BF16, {dim, cols}, sizeof(std::uint16_t),
                                    "scaled_add", "x", device);
    if (y.nb[0] != sizeof(std::uint16_t) || x.nb[0] != sizeof(std::uint16_t))
        invalid("x and y must have unit inner stride");
    common::operand::tensor(scale, DType::FP32, {cols}, sizeof(float), "scaled_add", "scale",
                            device);

    const auto y_blocks = common::operand::blocks(y, "scaled_add");
    if (common::operand::overlaps(y_blocks, common::operand::blocks(x, "scaled_add")))
        invalid("y must not overlap x");
    if (common::operand::overlaps(y_blocks, common::operand::range(scale, "scaled_add")))
        invalid("y must not overlap scale");

    const dim3 grid(static_cast<unsigned>((dim + kThreads - 1) / kThreads),
                    static_cast<unsigned>(std::min(cols, kGridYLimit)));
    scaled_add_kernel<<<grid, kThreads, 0, execution.stream()>>>(
        static_cast<__nv_bfloat16*>(y.data), y.nb[1] / static_cast<std::int64_t>(2),
        static_cast<const __nv_bfloat16*>(x.data), x.nb[1] / static_cast<std::int64_t>(2),
        static_cast<const float*>(scale.data), dim, cols);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
