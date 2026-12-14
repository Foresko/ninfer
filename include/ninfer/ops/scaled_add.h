#pragma once

#include "core/device.h"
#include "core/tensor.h"

namespace ninfer::ops {

/**
 * Per-column scaled residual addition:
 *
 *   y[:, c] = BF16(float(y[:, c]) + scale[c] * float(x[:, c]))
 *
 * x and y are BF16 [dim, cols] with ne[2]==1, ne[3]==1, unit inner stride nb[0]==sizeof(bf16),
 * and nb[1] >= dim*sizeof(bf16) divisible by sizeof(bf16). scale is contiguous FP32 [cols].
 * Columns where scale[c] == 0.0f leave y[:, c] untouched bit-for-bit.
 * Empty tensors (dim == 0 or cols == 0) perform no device work.
 */
void scaled_add(Tensor& y, const Tensor& x, const Tensor& scale, CudaExecutionView execution);

} // namespace ninfer::ops
