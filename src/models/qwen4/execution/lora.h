#pragma once

#include "core/buffer.h"
#include "models/qwen4/config.h"
#include "models/qwen4/execution/batch.h"
#include "ninfer/ops/lora.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace ninfer::models::qwen4::execution {

// Dense LoRA target identifiers matching the NIRLORA1 binary format (u16).
enum class LoraTarget : std::uint16_t {
    GdnInProjQkv = 0,
    GdnInProjZ   = 1,
    GdnOutProj   = 2,
    QsaQProj     = 3,
    QsaKProj     = 4,
    QsaVProj     = 5,
    QsaOProj     = 6,
    SharedGate   = 7,
    SharedUp     = 8,
    SharedDown   = 9,
    Count        = 10,
};

// Device-resident dense LoRA adapters indexed as [layer][target].
struct LoraAdapterSet {
    std::int32_t max_rank = 0;
    std::vector<DeviceBuffer> storage;
    std::vector<std::array<ops::LoraModuleSet, static_cast<std::size_t>(LoraTarget::Count)>> layers;

    [[nodiscard]] bool empty() const noexcept { return storage.empty(); }

    [[nodiscard]] std::uint32_t adapter_count() const noexcept {
        return static_cast<std::uint32_t>(storage.size());
    }

    [[nodiscard]] const ops::LoraModuleSet& module(std::size_t layer,
                                                   LoraTarget which) const noexcept {
        return layers[layer][static_cast<std::size_t>(which)];
    }

    [[nodiscard]] bool has(std::size_t layer, LoraTarget which) const noexcept {
        return layer < layers.size() && !module(layer, which).empty();
    }

    [[nodiscard]] bool has_shared(std::size_t layer) const noexcept {
        return has(layer, LoraTarget::SharedGate) || has(layer, LoraTarget::SharedUp) ||
               has(layer, LoraTarget::SharedDown);
    }
};

[[nodiscard]] inline ops::LoraRowSelection lora_row_selection(const BatchView& batch) {
    return {batch.lora_rows, batch.lora_token_rows, batch.tokens};
}

// Validates and uploads all configured NIRLORA1 adapter files against the Qwen4 TextConfig.
[[nodiscard]] LoraAdapterSet load_lora_adapters(std::span<const std::filesystem::path> paths,
                                                const TextConfig& text, Device device);

} // namespace ninfer::models::qwen4::execution
