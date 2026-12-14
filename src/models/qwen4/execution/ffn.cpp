#include "models/qwen4/execution/ffn.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/lora.h"
#include "ninfer/ops/moe.h"
#include "ninfer/ops/scaled_add.h"
#include "ninfer/ops/silu_mul.h"
#include "core/layout.h"

#include <algorithm>

namespace ninfer::models::qwen4::execution {
void feed_forward(const Tensor& input, const BlockParameters& layer, Tensor& output,
                  ops::MoeTokenValidity valid, MemoryArena& arena, CudaExecutionView cuda,
                  const LoraAdapterSet* lora, const ops::LoraRowSelection& lora_selection,
                  std::uint32_t lora_layer) {
    auto scope = arena.scope();
    if (const auto* dense = std::get_if<ops::SwiGLUWeights>(&layer.ffn)) {
        auto product = arena.alloc(DType::BF16, {dense->down.weight.k, input.ne[1]});
        {
            auto scratch = arena.scope();
            ops::linear_swiglu(input, dense->gate_up.weight, product, dense->gate_up.policy, arena,
                               cuda);
        }
        ops::linear(product, dense->down.weight, output, dense->down.policy, arena, cuda);
    } else {
        const auto& m = std::get<moe::Parameters>(layer.ffn);
        if (lora != nullptr && lora->has_shared(lora_layer)) {
            const auto m_tokens = input.ne[1];
            const auto h_dim    = m.shared.down.weight.n;
            const auto i_s      = m.shared.down.weight.k;

            auto shared_coeff = arena.alloc(DType::FP32, {m_tokens});
            auto gate_up_buf  = arena.alloc(DType::BF16, {2 * i_s, m_tokens});
            auto act_buf      = arena.alloc(DType::BF16, {i_s, m_tokens});
            auto shared_out   = arena.alloc(DType::BF16, {h_dim, m_tokens});

            {
                auto scratch = arena.scope();
                ops::topk_softmax_routed_moe(input, m.profile, m.control,
                                             {m.resident, m.activation_calibration}, m.subset,
                                             ops::MoeEpilogue::Write, output, shared_coeff, valid,
                                             arena, cuda);
            }
            {
                auto scratch = arena.scope();
                ops::linear(input, m.shared.gate_up.weight, gate_up_buf, m.shared.gate_up.policy,
                            arena, cuda);
            }
            auto interleaved = gate_up_buf.view({i_s, 2, m_tokens}).permute({0, 2, 1, 3});
            auto gate_view   = interleaved.slice(2, 0, 1);
            auto up_view     = interleaved.slice(2, 1, 1);
            {
                auto scratch = arena.scope();
                ops::lora_add(input, gate_view, lora->module(lora_layer, LoraTarget::SharedGate),
                              lora_selection, arena, cuda);
            }
            {
                auto scratch = arena.scope();
                ops::lora_add(input, up_view, lora->module(lora_layer, LoraTarget::SharedUp),
                              lora_selection, arena, cuda);
            }
            ops::silu_mul(gate_view, up_view, act_buf, cuda);
            {
                auto scratch = arena.scope();
                ops::linear(act_buf, m.shared.down.weight, shared_out, m.shared.down.policy, arena,
                            cuda);
            }
            {
                auto scratch = arena.scope();
                ops::lora_add(act_buf, shared_out, lora->module(lora_layer, LoraTarget::SharedDown),
                              lora_selection, arena, cuda);
            }
            ops::scaled_add(output, shared_out, shared_coeff, cuda);
        } else {
            moe::execute(input, m, m.resident, ops::MoeEpilogue::Write, output, valid, arena, cuda);
        }
    }
}

std::size_t feed_forward_workspace_bytes(const BlockProfile& layer, int first, int last,
                                         std::int32_t lora_max_rank) {
    if (const auto* dense = std::get_if<DenseFfnProfile>(&layer.ffn)) {
        const auto& gate = dense->gate_up;
        const auto& down = dense->down;
        WorkspaceLayoutBuilder workspace;
        (void)workspace.alloc(DType::BF16, {down.k, last});
        (void)workspace.alloc_bytes(
            std::max(ops::linear_swiglu_workspace_capacity_bytes(gate.qtype, gate.n, gate.k,
                                                                 gate.policy, first, last),
                     ops::linear_workspace_capacity_bytes(down.qtype, down.n, down.k, down.policy,
                                                          first, last)));
        return workspace.peak_bytes();
    }
    const auto& m     = std::get<MoeProfile>(layer.ffn);
    std::size_t bytes = moe::workspace_bytes(m.math, ops::MoeEpilogue::Write, first, last, m.subset);
    if (lora_max_rank > 0) {
        const auto& s = m.math.shared;
        WorkspaceLayoutBuilder workspace;
        (void)workspace.alloc(DType::FP32, {last});
        (void)workspace.alloc(DType::BF16, {2 * s.intermediate, last});
        (void)workspace.alloc(DType::BF16, {s.intermediate, last});
        (void)workspace.alloc(DType::BF16, {s.hidden, last});
        const std::size_t stage_scratch = std::max({
            ops::topk_softmax_routed_moe_workspace_capacity_bytes(
                m.math, m.subset, ops::MoeEpilogue::Write, first, last),
            ops::linear_workspace_capacity_bytes(s.gate_up_type, 2 * s.intermediate, s.hidden,
                                                 s.gate_up_policy, first, last),
            ops::linear_workspace_capacity_bytes(s.down_type, s.hidden, s.intermediate,
                                                 s.down_policy, first, last),
            ops::lora_workspace_capacity_bytes(lora_max_rank, first, last),
        });
        (void)workspace.alloc_bytes(stage_scratch);
        bytes = std::max(bytes, workspace.peak_bytes());
    }
    return bytes;
}
} // namespace ninfer::models::qwen4::execution
