#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr std::size_t kMaxLoraAdapters = 32;
inline constexpr std::int32_t kMaxLoraRank    = 256;

/**
 * Row selection for per-request LoRA application. Column c belongs to row
 * token_rows[c] when token_rows is present (packed prefill), otherwise to row
 * c / tokens_per_row. Row r selects adapter flags[r]:
 *   0           -> stock (column untouched bit-for-bit)
 *   1..N        -> adapter entry (index flags[r] - 1) if present with rank > 0
 * Out-of-range row indices or flags == 0 leave the column untouched bit-for-bit.
 */
struct LoraRowSelection {
    Tensor flags;      // Contiguous I32 [rows] on execution device
    Tensor token_rows; // Contiguous I32 [columns] on execution device, or empty
    std::int32_t tokens_per_row = 1;
};

/**
 * Device-resident low-rank weights for one adapter at a specific (layer, target) module.
 * Both matrices are BF16 in rank-outer row-major layout so K and N accesses are unit-stride:
 *   a:   BF16 [in_features, rank]  (row-major [rank, in_features], element [r, k] = a[r * in_features + k])
 *   b_t: BF16 [out_features, rank] (row-major [rank, out_features], element [r, i] = b_t[r * out_features + i])
 * Mathematical update on selected column c:
 *   y[:, c] += scale * sum_{r=0..rank-1} b_t[r, :] * (sum_k a[r, k] * x[k, c])
 * If rank == 0, this adapter has no weight for this module and columns selecting it are untouched.
 */
struct LoraAdapterWeight {
    const void* a             = nullptr;
    const void* b_t           = nullptr;
    std::int32_t rank         = 0;
    std::int32_t in_features  = 0;
    std::int32_t out_features = 0;
    float scale               = 0.0f;
};

/**
 * Per-module table of all adapters loaded in an engine instance, passed by value so CUDA Graph
 * capture/replay can dynamically mix stock and multiple adapter rows via flags / token_rows.
 */
struct LoraModuleSet {
    std::array<LoraAdapterWeight, kMaxLoraAdapters> adapters{};
    std::uint32_t count       = 0;
    std::int32_t max_rank     = 0;
    std::int32_t in_features  = 0;
    std::int32_t out_features = 0;

    [[nodiscard]] constexpr bool empty() const noexcept { return count == 0 || max_rank <= 0; }
};

/**
 * Caller-owned arena scratch required by lora_add / lora_add_split for any column count in
 * [min_columns, max_columns]. Starts from a 256-byte-aligned cursor. Returns 0 when max_rank <= 0.
 */
[[nodiscard]] std::size_t lora_workspace_capacity_bytes(std::int32_t max_rank,
                                                        std::int32_t min_columns,
                                                        std::int32_t max_columns);

/**
 * Applies in-place BF16 low-rank residual adaptation:
 *   y[:, c] += scale * B * (A * x[:, c])
 *
 * x is BF16 [in_features, cols] and y is BF16 [out_features, cols] with ne[2]==1, ne[3]==1,
 * unit inner stride nb[0]==sizeof(bf16), and nb[1] >= ne[0]*sizeof(bf16) divisible by sizeof(bf16).
 * Neither x nor y requires is_contiguous(), allowing column-strided slices such as Split/SwiGLU
 * gate/up views. If module.empty() or cols == 0, performs no device work.
 */
void lora_add(const Tensor& x, Tensor& y, const LoraModuleSet& module,
              const LoraRowSelection& selection, MemoryArena& workspace,
              CudaExecutionView execution);

/**
 * Split-output variant where module.out_features == y_first.ne[0] + y_second.ne[0] (e.g.
 * deinterleaved QsaQProj feeding separate query and output_gate tensors). Computes A * x[:, c]
 * once and adds B[0..n1)^T into y_first and B[n1..n1+n2)^T into y_second. Both outputs allow
 * column-strided nb[1] matching lora_add above. If module.empty() or cols == 0, no work is done.
 */
void lora_add_split(const Tensor& x, Tensor& y_first, Tensor& y_second, const LoraModuleSet& module,
                    const LoraRowSelection& selection, MemoryArena& workspace,
                    CudaExecutionView execution);

} // namespace ninfer::ops
