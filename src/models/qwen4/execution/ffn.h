#pragma once

#include "models/qwen4/execution/lora.h"
#include "models/qwen4/execution/parameters.h"

namespace ninfer::models::qwen4::execution {
void feed_forward(const Tensor&, const BlockParameters&, Tensor&, ops::MoeTokenValidity,
                  MemoryArena&, CudaExecutionView, const LoraAdapterSet* lora = nullptr,
                  const ops::LoraRowSelection& lora_selection = {}, std::uint32_t lora_layer = 0);
[[nodiscard]] std::size_t feed_forward_workspace_bytes(const BlockProfile&, int first, int last,
                                                       std::int32_t lora_max_rank = 0);
} // namespace ninfer::models::qwen4::execution
