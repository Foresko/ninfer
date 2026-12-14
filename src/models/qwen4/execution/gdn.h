#pragma once

#include "models/qwen4/execution/batch.h"
#include "models/qwen4/execution/lora.h"
#include "models/qwen4/execution/parameters.h"
#include "core/linear_attention_state.h"

namespace ninfer::models::qwen4::execution {

void gdn(const Tensor& input, const GdnConfig& c, const GdnParameters&, const BatchView&,
         const LinearAttentionStateView&, std::uint32_t state_index, const StateUpdate&,
         float epsilon, Tensor& output, MemoryArena&, CudaExecutionView,
         const LoraAdapterSet* lora = nullptr, std::uint32_t lora_layer = 0);

} // namespace ninfer::models::qwen4::execution
