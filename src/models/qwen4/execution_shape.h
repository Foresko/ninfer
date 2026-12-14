#pragma once

#include "ninfer/types.h"

namespace ninfer::models::qwen4 {

struct ExecutionShape {
    std::uint32_t max_context, max_concurrency, prefill_chunk, draft_tokens;
    KvCacheStorage kv_storage;
    EnginePurpose purpose;
    bool context_cache = false;
    bool cuda_graph    = false;
    bool gpu_timing    = false;
    SpeculativeLengthPolicy length_policy = SpeculativeLengthPolicy::Adaptive;
    LinearStateDType linear_state_dtype   = LinearStateDType::Float32;

    SpeculativeBackend speculative = SpeculativeBackend::None;
    bool narrow_dflash_targets     = false;

    // Residual projection file; empty disables it (requests may select only index 0).
    std::filesystem::path residual_projection;

    [[nodiscard]] std::uint32_t residual_projections() const noexcept {
        return residual_projection.empty() ? 0U : 1U;
    }

    // LoRA adapter files (.nirlora); empty disables LoRA capture and fallback paths.
    std::vector<std::filesystem::path> lora_adapters;

    [[nodiscard]] std::uint32_t lora_adapter_count() const noexcept {
        return static_cast<std::uint32_t>(lora_adapters.size());
    }

    bool operator==(const ExecutionShape&) const = default;
};

} // namespace ninfer::models::qwen4
