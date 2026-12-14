#pragma once

#include "models/common/vision/execution.h"

#include "core/tensor.h"
#include "core/gdn_replay_records.h"
#include "ninfer/ops/ragged.h"

#include <variant>
#include <vector>

namespace ninfer::models::qwen4::execution {

struct BatchView {
    std::int32_t tokens, batch;
    Tensor ids, positions, rope_positions, valid_columns;
    Tensor source_offsets, destination_offsets, table_rows;
    Tensor base_positions, record_offsets;
    std::uint32_t max_visible_tokens;
    Tensor live_rows;
    std::uint32_t active_tokens = 0;
    // Residual projection selection (empty when the Engine has none). Flags are I32 per batch
    // row or packed segment; token_rows maps packed columns to segments.
    Tensor projection_rows, projection_token_rows;
    // LoRA adapter selection (empty when the Engine has no LoRA adapters). Same indexing as above.
    Tensor lora_rows, lora_token_rows;
};

struct SequenceState {
    std::int64_t source, destination;
};

struct PackedPrefillState {
    ops::RaggedSequenceView ragged;
};

struct StepUpdate {};

struct VerifyRecords {
    const GdnReplayRecords& gdn;
};

using StateUpdate = std::variant<SequenceState, StepUpdate, VerifyRecords, PackedPrefillState>;

inline bool sequence_update(const StateUpdate& update) {
    return std::holds_alternative<SequenceState>(update) ||
           std::holds_alternative<PackedPrefillState>(update);
}

struct TextOutputs {
    Tensor sample;
    Tensor conditioning;
};

} // namespace ninfer::models::qwen4::execution
