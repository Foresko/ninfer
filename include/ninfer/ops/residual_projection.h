#pragma once

#include "core/device.h"
#include "core/tensor.h"

#include <cstdint>

namespace ninfer::ops {

/**
 * Row selection for residual_projection. Column c of x belongs to row
 * token_rows[c] when token_rows is present (packed prefill), otherwise to row
 * c / tokens_per_row (one block of columns per batch row). The projection runs
 * for a column only when its row index is in [0, flags.numel()) and
 * flags[row] != 0.
 */
struct ResidualProjectionRows {
    Tensor flags;      // I32 [rows]
    Tensor token_rows; // I32 [columns] or empty
    std::int32_t tokens_per_row = 1;
};

/**
 * Removes a low-rank subspace from selected columns of a sublayer output:
 *
 *   x[:, c] -= strength * B (B^T x[:, c])
 *
 * x is a contiguous BF16 [hidden, columns] tensor updated in place. basis is a
 * contiguous FP32 [hidden, rank] tensor holding the rank orthonormal columns of
 * B, stored rank-major (column r is basis.data + r * hidden). rank is 1..4.
 * Columns whose row flag is zero are left untouched bit for bit.
 */
void residual_projection(Tensor& x, const Tensor& basis, float strength,
                         const ResidualProjectionRows& rows, CudaExecutionView execution);

} // namespace ninfer::ops
