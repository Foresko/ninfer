#include "ninfer/ops/gdn_projected_conv.h"

#include "ops/common/host/operands.h"
#include "ops/linear_attention/gated_delta_net/input_conv/operands.h"
#include "ops/linear_attention/gated_delta_net/input_conv/projected_conv.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

namespace input = detail::gdn_input;

[[noreturn]] void invalid(const char* message) {
    throw std::invalid_argument(std::string("GDN projected conv: ") + message);
}

input::Geometry resolve_geometry(std::int32_t channels, std::int32_t query_rows,
                                 std::int32_t key_rows, std::int32_t value_rows) {
    if (query_rows == 2048 && key_rows == 2048 && value_rows == 4096 && channels == 8192)
        return {2048, 4096, 2048, 2048};
    if (query_rows == 2048 && key_rows == 2048 && value_rows == 6144 && channels == 10240)
        return {5120, 6144, 2048, 2048};
#if NINFER_TARGET_SPARK
    if (query_rows == 1024 && key_rows == 1024 && value_rows == 3072 && channels == 5120)
        return {2560, 3072, 1024, 1024};
#endif
    invalid("unregistered channel geometry");
}

input::Batch validate_operands(const Tensor& projected, const Tensor& conv_weight,
                               const ConstStateFieldView& source, const Tensor& valid_columns,
                               const Tensor& query, const Tensor& key, const Tensor& value,
                               input::Publication publication, CudaExecutionView execution) {
    const std::int32_t channels   = projected.ne[0];
    const std::int32_t tokens     = projected.ne[1];
    const std::int32_t batch_rows = projected.ne[2];
    if (tokens <= 0 || batch_rows <= 0 ||
        std::int64_t{batch_rows} * tokens > std::numeric_limits<std::int32_t>::max())
        invalid("invalid batch or token extent");
    if (publication == input::Publication::Update && tokens != 1)
        invalid("update requires T == 1");
    if (publication == input::Publication::Record && (tokens < 2 || tokens > 16))
        invalid("record requires T in [2, 16]");
    if (batch_rows > 1 && tokens > 16) invalid("multi-row batch requires T <= 16");

    const auto geom   = resolve_geometry(channels, query.ne[0], key.ne[0], value.ne[0]);
    const auto device = execution.device();

    common::operand::tensor(projected, DType::BF16, {geom.channels(), tokens, batch_rows}, 16,
                            "GDN projected conv", "projected", device);
    common::operand::tensor(conv_weight, DType::BF16, {geom.channels(), 4}, 16,
                            "GDN projected conv", "conv_weight", device);
    common::operand::state_field(source, DType::BF16, {geom.channels(), 3}, 16,
                                 "GDN projected conv", "source", device);
    if (source.field.layers != 1 || source.records.byte_offsets.ne[0] != batch_rows)
        invalid("source row count differs from batch");
    if (valid_columns.data != nullptr) {
        common::operand::tensor(valid_columns, DType::I32, {batch_rows}, alignof(std::int32_t),
                                "GDN projected conv", "valid_columns", device);
    }
    common::operand::tensor(query, DType::BF16, {geom.query_rows, tokens, batch_rows}, 16,
                            "GDN projected conv", "query", device);
    common::operand::tensor(key, DType::BF16, {geom.key_rows, tokens, batch_rows}, 16,
                            "GDN projected conv", "key", device);
    common::operand::tensor(value, DType::BF16, {geom.value_rows, tokens, batch_rows}, 16,
                            "GDN projected conv", "value", device);
    return {tokens, batch_rows};
}

void validate_disjoint(std::span<const Tensor* const> tensors, const Tensor* alias_a = nullptr,
                       const Tensor* alias_b = nullptr) {
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        if (!tensors[i] || !tensors[i]->data) continue;
        for (std::size_t j = i + 1; j < tensors.size(); ++j) {
            if (!tensors[j] || !tensors[j]->data) continue;
            if ((tensors[i] == alias_a && tensors[j] == alias_b) ||
                (tensors[j] == alias_a && tensors[i] == alias_b))
                continue;
            if (common::operand::overlaps(common::operand::blocks(*tensors[i], "GDN projected conv"),
                                          common::operand::blocks(*tensors[j], "GDN projected conv")))
                invalid("operands must not overlap");
        }
    }
}

} // namespace

void gdn_projected_conv_update(const Tensor& projected, const Tensor& conv_weight,
                               ConstStateFieldView source, StateFieldView destination,
                               const Tensor& valid_columns, Tensor& query, Tensor& key,
                               Tensor& value, CudaExecutionView execution) {
    const auto batch =
        validate_operands(projected, conv_weight, source, valid_columns, query, key, value,
                          input::Publication::Update, execution);
    input::validate_update_destination(destination, projected.ne[0], batch, execution.device());
    const std::array<const Tensor*, 8> all{&projected,
                                           &conv_weight,
                                           &source.records.byte_offsets,
                                           &destination.records.byte_offsets,
                                           &valid_columns,
                                           &query,
                                           &key,
                                           &value};
    validate_disjoint(all, &source.records.byte_offsets, &destination.records.byte_offsets);

    const input::HistoryDestination publication{
        destination.records.storage.data,
        static_cast<const std::int64_t*>(destination.records.byte_offsets.data), nullptr,
        destination.field.tensor.region.offset, 0};
    detail::launch_gdn_projected_conv_snapshot(projected, conv_weight, source, valid_columns,
                                               publication, query, key, value, execution.stream());
}

void gdn_projected_conv_record(const Tensor& conv_record, const Tensor& conv_weight,
                               ConstStateFieldView source, const Tensor& valid_columns,
                               Tensor& query, Tensor& key, Tensor& value,
                               CudaExecutionView execution) {
    (void)validate_operands(conv_record, conv_weight, source, valid_columns, query, key, value,
                            input::Publication::Record, execution);
    const std::array<const Tensor*, 7> all{
        &conv_record, &conv_weight, &source.records.byte_offsets, &valid_columns, &query, &key,
        &value};
    validate_disjoint(all);

    detail::launch_gdn_projected_conv_record(conv_record, conv_weight, source, valid_columns, query,
                                             key, value, execution.stream());
}

} // namespace ninfer::ops
