#include "ops/suite.h"
#include "ninfer/ops/residual_projection.h"
#include "cuda_fixture.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// The result is one BF16 rounding of an FP32 update; the absolute term covers FP32
// accumulation of the coefficients when the update nearly cancels the value.
constexpr PointwiseCriterion residual_projection_criterion() {
    return {/*absolute*/ 1e-4, /*relative*/ 3.95e-3};
}

// Rank-major orthonormal columns: basis[r * hidden + i].
std::vector<float> orthonormal_basis(int hidden, int rank, std::uint32_t seed) {
    std::vector<float> raw(static_cast<std::size_t>(hidden) * rank);
    fill_uniform(raw, seed, -1.0f, 1.0f);
    std::vector<double> q(raw.begin(), raw.end());
    for (int r = 0; r < rank; ++r) {
        double* column = q.data() + static_cast<std::size_t>(r) * hidden;
        for (int p = 0; p < r; ++p) {
            const double* previous = q.data() + static_cast<std::size_t>(p) * hidden;
            double dot             = 0.0;
            for (int i = 0; i < hidden; ++i) dot += column[i] * previous[i];
            for (int i = 0; i < hidden; ++i) column[i] -= dot * previous[i];
        }
        double norm = 0.0;
        for (int i = 0; i < hidden; ++i) norm += column[i] * column[i];
        norm = std::sqrt(norm);
        for (int i = 0; i < hidden; ++i) column[i] /= norm;
    }
    return {q.begin(), q.end()};
}

struct Case {
    int hidden                       = 2048;
    int rank                         = 2;
    float strength                   = 1.5f;
    std::vector<std::int32_t> flags  = {};
    std::vector<std::int32_t> tokens = {}; // token_rows; empty selects tokens_per_row
    int columns                      = 0;
    int tokens_per_row               = 1;
    std::uint32_t seed               = 1;
};

int run_case(const std::string& label, const Case& c) {
    const std::size_t count = static_cast<std::size_t>(c.hidden) * c.columns;
    std::vector<float> x(count);
    fill_uniform(x, c.seed, -8.0f, 8.0f);
    round_to_bf16(x);
    const std::vector<float> basis = orthonormal_basis(c.hidden, c.rank, c.seed + 1);

    std::vector<double> expected(x.begin(), x.end());
    std::vector<bool> projected(c.columns, false);
    const int rows = static_cast<int>(c.flags.size());
    for (int column = 0; column < c.columns; ++column) {
        const int row = c.tokens.empty() ? column / c.tokens_per_row : c.tokens[column];
        if (row < 0 || row >= rows || c.flags[row] == 0) continue;
        projected[column]   = true;
        double* values      = expected.data() + static_cast<std::size_t>(column) * c.hidden;
        const float* source = x.data() + static_cast<std::size_t>(column) * c.hidden;
        for (int r = 0; r < c.rank; ++r) {
            const float* b = basis.data() + static_cast<std::size_t>(r) * c.hidden;
            double dot     = 0.0;
            for (int i = 0; i < c.hidden; ++i) dot += static_cast<double>(source[i]) * b[i];
            const double coefficient = static_cast<double>(c.strength) * dot;
            for (int i = 0; i < c.hidden; ++i) values[i] -= coefficient * b[i];
        }
    }

    std::vector<std::uint16_t> x_bits(count);
    for (std::size_t i = 0; i < count; ++i) x_bits[i] = f32_to_bf16(x[i]);
    GuardedDeviceBuffer device_x(count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_basis(basis.size() * sizeof(float));
    GuardedDeviceBuffer device_flags(c.flags.size() * sizeof(std::int32_t));
    device_x.copy_from_host(x_bits.data(), device_x.bytes());
    device_basis.copy_from_host(basis.data(), device_basis.bytes());
    device_flags.copy_from_host(c.flags.data(), device_flags.bytes());
    std::optional<GuardedDeviceBuffer> device_tokens;
    if (!c.tokens.empty()) {
        device_tokens.emplace(c.tokens.size() * sizeof(std::int32_t));
        device_tokens->copy_from_host(c.tokens.data(), device_tokens->bytes());
    }

    Tensor x_tensor(device_x.span(), DType::BF16, {c.hidden, c.columns});
    Tensor basis_tensor(device_basis.span(), DType::FP32, {c.hidden, c.rank});
    ops::ResidualProjectionRows selection{
        .flags = Tensor(device_flags.span(), DType::I32, {rows}),
        .token_rows =
            device_tokens ? Tensor(device_tokens->span(), DType::I32, {c.columns}) : Tensor{},
        .tokens_per_row = c.tokens_per_row,
    };
    ops::residual_projection(x_tensor, basis_tensor, c.strength, selection,
                             ninfer::test::cuda_environment().default_execution);
    cuda_synchronize();

    const auto got_bits = from_device<std::uint16_t>(device_x.data(), count);
    int failures        = verify_pointwise(label, from_device_bf16(device_x.data(), count), expected,
                                           residual_projection_criterion());
    std::vector<std::uint16_t> kept_got, kept_input;
    for (int column = 0; column < c.columns; ++column) {
        if (projected[column]) continue;
        const std::size_t begin = static_cast<std::size_t>(column) * c.hidden;
        kept_got.insert(kept_got.end(), got_bits.begin() + begin,
                        got_bits.begin() + begin + c.hidden);
        kept_input.insert(kept_input.end(), x_bits.begin() + begin,
                          x_bits.begin() + begin + c.hidden);
    }
    failures += verify_exact((label + " unselected columns unchanged").c_str(), kept_got,
                             kept_input);
    failures += device_x.verify_guards((label + " x").c_str());
    failures += device_basis.verify_guards((label + " basis").c_str());
    failures += device_flags.verify_guards((label + " flags").c_str());
    if (device_tokens) failures += device_tokens->verify_guards((label + " tokens").c_str());
    return failures;
}

} // namespace

void add_residual_projection_cases(ninfer::test::OpSuite& suite) {
    // Batch rows of two tokens each; the middle row stays stock.
    suite.add("residual_projection/rows/2048/rank2", [] {
        return run_case("residual_projection rows [2048,6] rank 2",
                        {.flags = {1, 0, 1}, .columns = 6, .tokens_per_row = 2, .seed = 11u});
    }, {{"execution", "eager"}});
    // Packed prefill: token -> segment map with padding (-1) and an out-of-range segment.
    suite.add("residual_projection/tokens/2048/rank2", [] {
        return run_case("residual_projection tokens [2048,8] rank 2",
                        {.flags   = {0, 1, 1},
                         .tokens  = {0, 0, 1, 2, 2, 2, -1, 3},
                         .columns = 8,
                         .seed    = 21u});
    }, {{"execution", "eager"}});
    suite.add("residual_projection/rows/5120/rank1", [] {
        return run_case("residual_projection rows [5120,3] rank 1",
                        {.hidden = 5120, .rank = 1, .strength = 1.0f, .flags = {1, 1, 0},
                         .columns = 3, .seed = 31u});
    }, {{"execution", "eager"}});
    suite.add("residual_projection/rows/1152/rank4", [] {
        return run_case("residual_projection rows [1152,4] rank 4",
                        {.hidden = 1152, .rank = 4, .strength = -0.5f, .flags = {1, 0, 1, 1},
                         .columns = 4, .seed = 41u});
    }, {{"execution", "eager"}});
    suite.add("residual_projection/rows/2048/rank3", [] {
        return run_case("residual_projection rows [2048,9] rank 3",
                        {.rank = 3, .flags = {1, 0, 1}, .columns = 9, .tokens_per_row = 3,
                         .seed = 51u});
    }, {{"execution", "eager"}});
}
