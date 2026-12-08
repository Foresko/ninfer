#pragma once

#include "core/buffer.h"
#include "core/tensor.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace ninfer::models::qwen4::execution {

// Directional ablation applied at run time instead of baked into the weights. For each listed
// Main layer the attention/linear-attention output and the FFN output each lose the component in
// span(B): y -= strength * B (B^T y). With one B per layer this equals editing every residual
// writer of that layer as W' = W - strength * B B^T W, the form of an abliteration LoRA.
//
// File format (little-endian), produced by tools/residual_projection/from_peft.py:
//   char magic[8] = "NIRPROJ1"
//   u32 hidden, u32 rank (1..4), u32 entries
//   entries x { u32 layer, f32 strength, f32 basis[rank][hidden] }
// Each basis must be orthonormal: the loader checks the Gram matrix against the identity.
struct ResidualProjection {
    struct Layer {
        Tensor basis; // FP32 [hidden, rank], rank-major
        float strength = 0.0F;
    };

    DeviceBuffer storage;
    std::vector<std::optional<Layer>> layers; // indexed by Main layer

    [[nodiscard]] const Layer* layer(std::uint32_t index) const noexcept {
        return index < layers.size() && layers[index] ? &*layers[index] : nullptr;
    }
};

[[nodiscard]] ResidualProjection load_residual_projection(const std::filesystem::path& path,
                                                          std::uint32_t hidden,
                                                          std::uint32_t main_layers,
                                                          Device device);

} // namespace ninfer::models::qwen4::execution
