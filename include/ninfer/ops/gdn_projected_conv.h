#pragma once

#include "core/device.h"
#include "core/record_view.h"
#include "core/tensor.h"

namespace ninfer::ops {

/**
 * Evaluates four-tap causal depthwise convolution + SiLU + channel split from already-projected
 * GDN inputs (BF16 [C, 1, B], C = 2*Q + V) and writes the updated BF16 [C, 3] convolution history
 * into `destination` state fields (single-token batched step update, T = 1).
 *
 * Follows the same geometry, alignment, prefix validity (`valid_columns`), and source/destination
 * aliasing contract as `gdn_input_proj_conv_update`, without running the input linear projection
 * or control projection. Requires no workspace scratch.
 */
void gdn_projected_conv_update(const Tensor& projected, const Tensor& conv_weight,
                               ConstStateFieldView source, StateFieldView destination,
                               const Tensor& valid_columns, Tensor& query, Tensor& key,
                               Tensor& value, CudaExecutionView execution);

/**
 * Evaluates four-tap causal depthwise convolution + SiLU + channel split from already-projected
 * GDN record storage (`conv_record` BF16 [C, T, B], C = 2*Q + V, T = 2..16, B >= 1) and read-only
 * source convolution history `source`. Does not modify `conv_record` or `source`.
 * Requires no workspace scratch.
 */
void gdn_projected_conv_record(const Tensor& conv_record, const Tensor& conv_weight,
                               ConstStateFieldView source, const Tensor& valid_columns,
                               Tensor& query, Tensor& key, Tensor& value,
                               CudaExecutionView execution);

} // namespace ninfer::ops
