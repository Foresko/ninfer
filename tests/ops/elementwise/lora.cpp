#include "ops/suite.h"
#include "ninfer/ops/lora.h"
#include "ninfer/ops/scaled_add.h"
#include "cuda_fixture.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr PointwiseCriterion lora_bf16_criterion() {
    return {/*absolute*/ 5e-4, /*relative*/ 4.5e-3};
}

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

struct AdapterSpec {
    int rank    = 0;
    float scale = 1.0f;
    std::vector<float> a;   // [rank, in_features]
    std::vector<float> b_t; // [rank, out_features]
};

struct AdapterDeviceBacking {
    std::optional<GuardedDeviceBuffer> a;
    std::optional<GuardedDeviceBuffer> b_t;
};

int run_lora_add_case(const std::string& label, int in_f, int out_f, int cols,
                      const std::vector<AdapterSpec>& specs,
                      const std::vector<std::int32_t>& flags,
                      const std::vector<std::int32_t>& token_rows, int tokens_per_row,
                      std::uint32_t seed) {
    std::vector<float> x(static_cast<std::size_t>(in_f) * cols);
    std::vector<float> y(static_cast<std::size_t>(out_f) * cols);
    fill_uniform(x, seed, -2.0f, 2.0f);
    fill_uniform(y, seed + 1, -4.0f, 4.0f);
    round_to_bf16(x);
    round_to_bf16(y);

    std::vector<double> expected(y.begin(), y.end());
    std::vector<bool> updated(cols, false);
    const int num_rows = static_cast<int>(flags.size());
    for (int col = 0; col < cols; ++col) {
        const int row = token_rows.empty() ? col / tokens_per_row : token_rows[col];
        if (row < 0 || row >= num_rows) continue;
        const int ad = flags[row];
        if (ad <= 0 || static_cast<std::size_t>(ad) > specs.size()) continue;
        const auto& sp = specs[ad - 1];
        if (sp.rank <= 0) continue;
        updated[col] = true;
        std::vector<double> h(sp.rank, 0.0);
        for (int r = 0; r < sp.rank; ++r) {
            for (int k = 0; k < in_f; ++k) {
                h[r] += static_cast<double>(sp.a[static_cast<std::size_t>(r) * in_f + k]) *
                        static_cast<double>(x[static_cast<std::size_t>(col) * in_f + k]);
            }
        }
        for (int n = 0; n < out_f; ++n) {
            double acc = 0.0;
            for (int r = 0; r < sp.rank; ++r) {
                acc += static_cast<double>(sp.b_t[static_cast<std::size_t>(r) * out_f + n]) * h[r];
            }
            expected[static_cast<std::size_t>(col) * out_f + n] +=
                static_cast<double>(sp.scale) * acc;
        }
    }

    const auto x_bits = encode_bf16(x);
    const auto y_bits = encode_bf16(y);
    GuardedDeviceBuffer dev_x(x_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer dev_y(y_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer dev_flags(flags.size() * sizeof(std::int32_t));
    dev_x.copy_from_host(x_bits.data(), dev_x.bytes());
    dev_y.copy_from_host(y_bits.data(), dev_y.bytes());
    dev_flags.copy_from_host(flags.data(), dev_flags.bytes());

    std::optional<GuardedDeviceBuffer> dev_tokens;
    if (!token_rows.empty()) {
        dev_tokens.emplace(token_rows.size() * sizeof(std::int32_t));
        dev_tokens->copy_from_host(token_rows.data(), dev_tokens->bytes());
    }

    std::vector<AdapterDeviceBacking> backing(specs.size());
    ops::LoraModuleSet module{};
    module.count        = static_cast<std::uint32_t>(specs.size());
    module.in_features  = in_f;
    module.out_features = out_f;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        if (specs[i].rank <= 0) continue;
        module.max_rank = std::max(module.max_rank, specs[i].rank);
        const auto a_bits = encode_bf16(specs[i].a);
        const auto b_bits = encode_bf16(specs[i].b_t);
        backing[i].a.emplace(a_bits.size() * sizeof(std::uint16_t));
        backing[i].b_t.emplace(b_bits.size() * sizeof(std::uint16_t));
        backing[i].a->copy_from_host(a_bits.data(), backing[i].a->bytes());
        backing[i].b_t->copy_from_host(b_bits.data(), backing[i].b_t->bytes());
        module.adapters[i] = {backing[i].a->data(), backing[i].b_t->data(), specs[i].rank, in_f,
                              out_f, specs[i].scale};
    }

    const auto cap = ops::lora_workspace_capacity_bytes(module.max_rank, cols, cols);
    GuardedDeviceBuffer dev_ws(std::max<std::size_t>(cap, 256));
    MemoryArena arena(dev_ws.span());

    Tensor x_tensor(dev_x.span(), DType::BF16, {in_f, cols});
    Tensor y_tensor(dev_y.span(), DType::BF16, {out_f, cols});
    ops::LoraRowSelection sel{
        .flags          = Tensor(dev_flags.span(), DType::I32, {num_rows}),
        .token_rows     = dev_tokens ? Tensor(dev_tokens->span(), DType::I32,
                                              {static_cast<std::int32_t>(token_rows.size())})
                                     : Tensor{},
        .tokens_per_row = tokens_per_row,
    };

    ops::lora_add(x_tensor, y_tensor, module, sel, arena,
                  cuda_environment().default_execution);
    cuda_synchronize();

    const auto got_bits = from_device<std::uint16_t>(dev_y.data(), y_bits.size());
    int failures        = verify_pointwise(label, from_device_bf16(dev_y.data(), y_bits.size()),
                                           expected, lora_bf16_criterion());
    std::vector<std::uint16_t> kept_got, kept_ref;
    for (int col = 0; col < cols; ++col) {
        if (updated[col]) continue;
        const std::size_t beg = static_cast<std::size_t>(col) * out_f;
        kept_got.insert(kept_got.end(), got_bits.begin() + beg, got_bits.begin() + beg + out_f);
        kept_ref.insert(kept_ref.end(), y_bits.begin() + beg, y_bits.begin() + beg + out_f);
    }
    failures += verify_exact((label + " untouched columns").c_str(), kept_got, kept_ref);
    failures += dev_x.verify_guards((label + " x").c_str());
    failures += dev_y.verify_guards((label + " y").c_str());
    failures += dev_flags.verify_guards((label + " flags").c_str());
    failures += dev_ws.verify_guards((label + " workspace").c_str());
    if (dev_tokens) failures += dev_tokens->verify_guards((label + " token_rows").c_str());
    return failures;
}

int run_strided_shared_gate_up_case() {
    constexpr int in_f  = 256;
    constexpr int half  = 512;
    constexpr int cols  = 11;
    constexpr int rank  = 16;
    constexpr float scl = 1.0f;

    std::vector<float> x(static_cast<std::size_t>(in_f) * cols);
    std::vector<float> buf(static_cast<std::size_t>(2 * half) * cols);
    std::vector<float> a_g(rank * in_f), b_g(rank * half), a_u(rank * in_f), b_u(rank * half);
    fill_uniform(x, 701u, -2.0f, 2.0f);
    fill_uniform(buf, 702u, -3.0f, 3.0f);
    fill_uniform(a_g, 703u, -0.5f, 0.5f);
    fill_uniform(b_g, 704u, -0.5f, 0.5f);
    fill_uniform(a_u, 705u, -0.5f, 0.5f);
    fill_uniform(b_u, 706u, -0.5f, 0.5f);
    round_to_bf16(x);
    round_to_bf16(buf);
    round_to_bf16(a_g);
    round_to_bf16(b_g);
    round_to_bf16(a_u);
    round_to_bf16(b_u);

    const std::vector<std::int32_t> flags{1, 0, 1};
    const std::vector<std::int32_t> token_rows{0, 0, 1, 1, 2, 2, 0, 2, 1, 0, -1};

    std::vector<double> expected(buf.begin(), buf.end());
    std::vector<bool> updated(cols, false);
    for (int col = 0; col < cols; ++col) {
        const int r = token_rows[col];
        if (r < 0 || r >= 3 || flags[r] == 0) continue;
        updated[col] = true;
        std::vector<double> hg(rank, 0.0), hu(rank, 0.0);
        for (int ri = 0; ri < rank; ++ri) {
            for (int k = 0; k < in_f; ++k) {
                const double xv = x[static_cast<std::size_t>(col) * in_f + k];
                hg[ri] += a_g[ri * in_f + k] * xv;
                hu[ri] += a_u[ri * in_f + k] * xv;
            }
        }
        for (int n = 0; n < half; ++n) {
            double dg = 0.0, du = 0.0;
            for (int ri = 0; ri < rank; ++ri) {
                dg += b_g[ri * half + n] * hg[ri];
                du += b_u[ri * half + n] * hu[ri];
            }
            expected[static_cast<std::size_t>(col) * (2 * half) + n] += scl * dg;
            expected[static_cast<std::size_t>(col) * (2 * half) + half + n] += scl * du;
        }
    }

    const auto x_bits   = encode_bf16(x);
    const auto buf_bits = encode_bf16(buf);
    GuardedDeviceBuffer dev_x(x_bits.size() * 2), dev_buf(buf_bits.size() * 2);
    GuardedDeviceBuffer dev_ag(a_g.size() * 2), dev_bg(b_g.size() * 2);
    GuardedDeviceBuffer dev_au(a_u.size() * 2), dev_bu(b_u.size() * 2);
    GuardedDeviceBuffer dev_flags(flags.size() * 4), dev_tok(token_rows.size() * 4);
    dev_x.copy_from_host(x_bits.data(), dev_x.bytes());
    dev_buf.copy_from_host(buf_bits.data(), dev_buf.bytes());
    dev_ag.copy_from_host(encode_bf16(a_g).data(), dev_ag.bytes());
    dev_bg.copy_from_host(encode_bf16(b_g).data(), dev_bg.bytes());
    dev_au.copy_from_host(encode_bf16(a_u).data(), dev_au.bytes());
    dev_bu.copy_from_host(encode_bf16(b_u).data(), dev_bu.bytes());
    dev_flags.copy_from_host(flags.data(), dev_flags.bytes());
    dev_tok.copy_from_host(token_rows.data(), dev_tok.bytes());

    Tensor x_t(dev_x.span(), DType::BF16, {in_f, cols});
    Tensor packed(dev_buf.span(), DType::BF16, {half, 2, cols});
    auto gate_view = packed.permute({0, 2, 1, 3}).slice(2, 0, 1);
    auto up_view   = packed.permute({0, 2, 1, 3}).slice(2, 1, 1);

    ops::LoraModuleSet mg{};
    mg.count = 1;
    mg.max_rank = rank;
    mg.in_features = in_f;
    mg.out_features = half;
    mg.adapters[0]  = {dev_ag.data(), dev_bg.data(), rank, in_f, half, scl};

    ops::LoraModuleSet mu{};
    mu.count = 1;
    mu.max_rank = rank;
    mu.in_features = in_f;
    mu.out_features = half;
    mu.adapters[0]  = {dev_au.data(), dev_bu.data(), rank, in_f, half, scl};

    ops::LoraRowSelection sel{
        .flags      = Tensor(dev_flags.span(), DType::I32, {3}),
        .token_rows = Tensor(dev_tok.span(), DType::I32, {cols}),
    };
    GuardedDeviceBuffer dev_ws(ops::lora_workspace_capacity_bytes(rank, cols, cols) + 256);
    MemoryArena arena(dev_ws.span());

    ops::lora_add(x_t, gate_view, mg, sel, arena, cuda_environment().default_execution);
    ops::lora_add(x_t, up_view, mu, sel, arena, cuda_environment().default_execution);
    cuda_synchronize();

    int failures = verify_pointwise("lora_add/strided_gate_up",
                                    from_device_bf16(dev_buf.data(), buf_bits.size()), expected,
                                    lora_bf16_criterion());
    const auto got = from_device<std::uint16_t>(dev_buf.data(), buf_bits.size());
    std::vector<std::uint16_t> kept_got, kept_ref;
    for (int col = 0; col < cols; ++col) {
        if (updated[col]) continue;
        const std::size_t beg = static_cast<std::size_t>(col) * (2 * half);
        kept_got.insert(kept_got.end(), got.begin() + beg, got.begin() + beg + 2 * half);
        kept_ref.insert(kept_ref.end(), buf_bits.begin() + beg, buf_bits.begin() + beg + 2 * half);
    }
    failures += verify_exact("lora_add/strided_gate_up untouched", kept_got, kept_ref);
    failures += dev_buf.verify_guards("strided buf");
    return failures;
}

int run_split_and_scaled_add_case() {
    constexpr int in_f  = 256;
    constexpr int q_dim = 512;
    constexpr int cols  = 5;
    constexpr int rank  = 16;
    constexpr float scl = 1.0f;

    std::vector<float> x(in_f * cols), y1(q_dim * cols), y2(q_dim * cols);
    std::vector<float> a(rank * in_f), b_t(rank * (2 * q_dim));
    fill_uniform(x, 801u, -2.0f, 2.0f);
    fill_uniform(y1, 802u, -3.0f, 3.0f);
    fill_uniform(y2, 803u, -3.0f, 3.0f);
    fill_uniform(a, 804u, -0.5f, 0.5f);
    fill_uniform(b_t, 805u, -0.5f, 0.5f);
    round_to_bf16(x);
    round_to_bf16(y1);
    round_to_bf16(y2);
    round_to_bf16(a);
    round_to_bf16(b_t);

    const std::vector<std::int32_t> flags{1, 0, 1, 0, 1};
    std::vector<double> exp1(y1.begin(), y1.end()), exp2(y2.begin(), y2.end());
    for (int c = 0; c < cols; ++c) {
        if (flags[c] == 0) continue;
        std::vector<double> h(rank, 0.0);
        for (int r = 0; r < rank; ++r)
            for (int k = 0; k < in_f; ++k) h[r] += a[r * in_f + k] * x[c * in_f + k];
        for (int n = 0; n < q_dim; ++n) {
            double d1 = 0.0, d2 = 0.0;
            for (int r = 0; r < rank; ++r) {
                d1 += b_t[r * (2 * q_dim) + n] * h[r];
                d2 += b_t[r * (2 * q_dim) + q_dim + n] * h[r];
            }
            exp1[c * q_dim + n] += scl * d1;
            exp2[c * q_dim + n] += scl * d2;
        }
    }

    const auto x_bits = encode_bf16(x), y1_bits = encode_bf16(y1), y2_bits = encode_bf16(y2);
    GuardedDeviceBuffer dev_x(x_bits.size() * 2), dev_y1(y1_bits.size() * 2),
        dev_y2(y2_bits.size() * 2), dev_a(a.size() * 2), dev_bt(b_t.size() * 2),
        dev_flags(flags.size() * 4), dev_scale(cols * 4);
    dev_x.copy_from_host(x_bits.data(), dev_x.bytes());
    dev_y1.copy_from_host(y1_bits.data(), dev_y1.bytes());
    dev_y2.copy_from_host(y2_bits.data(), dev_y2.bytes());
    dev_a.copy_from_host(encode_bf16(a).data(), dev_a.bytes());
    dev_bt.copy_from_host(encode_bf16(b_t).data(), dev_bt.bytes());
    dev_flags.copy_from_host(flags.data(), dev_flags.bytes());

    Tensor xt(dev_x.span(), DType::BF16, {in_f, cols});
    Tensor yt1(dev_y1.span(), DType::BF16, {q_dim, cols});
    Tensor yt2(dev_y2.span(), DType::BF16, {q_dim, cols});
    ops::LoraModuleSet m{};
    m.count        = 1;
    m.max_rank     = rank;
    m.in_features  = in_f;
    m.out_features = 2 * q_dim;
    m.adapters[0]  = {dev_a.data(), dev_bt.data(), rank, in_f, 2 * q_dim, scl};

    GuardedDeviceBuffer dev_ws(ops::lora_workspace_capacity_bytes(rank, cols, cols) + 256);
    MemoryArena arena(dev_ws.span());
    ops::LoraRowSelection sel{.flags = Tensor(dev_flags.span(), DType::I32, {cols})};

    ops::lora_add_split(xt, yt1, yt2, m, sel, arena, cuda_environment().default_execution);
    cuda_synchronize();

    int failures = verify_pointwise("lora_add_split y1",
                                    from_device_bf16(dev_y1.data(), y1_bits.size()), exp1,
                                    lora_bf16_criterion());
    failures += verify_pointwise("lora_add_split y2",
                                 from_device_bf16(dev_y2.data(), y2_bits.size()), exp2,
                                 lora_bf16_criterion());

    // Now test ops::scaled_add on y1 += scale * y2 with column 1 and 3 exact zero scale.
    const std::vector<float> scales{0.75f, 0.0f, -0.5f, 0.0f, 1.25f};
    dev_scale.copy_from_host(scales.data(), dev_scale.bytes());
    const auto before_y1_bits = from_device<std::uint16_t>(dev_y1.data(), y1_bits.size());
    const auto before_y1_f32  = from_device_bf16(dev_y1.data(), y1_bits.size());
    const auto y2_f32         = from_device_bf16(dev_y2.data(), y2_bits.size());
    std::vector<double> exp_scaled(before_y1_f32.begin(), before_y1_f32.end());
    for (int c = 0; c < cols; ++c) {
        if (scales[c] == 0.0f) continue;
        for (int n = 0; n < q_dim; ++n)
            exp_scaled[c * q_dim + n] += static_cast<double>(scales[c]) * y2_f32[c * q_dim + n];
    }

    Tensor st(dev_scale.span(), DType::FP32, {cols});
    ops::scaled_add(yt1, yt2, st, cuda_environment().default_execution);
    cuda_synchronize();

    failures += verify_pointwise("scaled_add", from_device_bf16(dev_y1.data(), y1_bits.size()),
                                 exp_scaled, lora_bf16_criterion());
    const auto after_y1_bits = from_device<std::uint16_t>(dev_y1.data(), y1_bits.size());
    std::vector<std::uint16_t> zero_got, zero_ref;
    for (int c : {1, 3}) {
        const std::size_t beg = static_cast<std::size_t>(c) * q_dim;
        zero_got.insert(zero_got.end(), after_y1_bits.begin() + beg,
                        after_y1_bits.begin() + beg + q_dim);
        zero_ref.insert(zero_ref.end(), before_y1_bits.begin() + beg,
                        before_y1_bits.begin() + beg + q_dim);
    }
    failures += verify_exact("scaled_add zero scale untouched", zero_got, zero_ref);
    failures += dev_y1.verify_guards("split/scaled y1");
    failures += dev_y2.verify_guards("split/scaled y2");
    return failures;
}

AdapterSpec make_spec(int rank, int in_f, int out_f, float scale, std::uint32_t seed) {
    AdapterSpec sp{rank, scale, std::vector<float>(rank * in_f), std::vector<float>(rank * out_f)};
    fill_uniform(sp.a, seed, -0.5f, 0.5f);
    fill_uniform(sp.b_t, seed + 1, -0.5f, 0.5f);
    round_to_bf16(sp.a);
    round_to_bf16(sp.b_t);
    return sp;
}

} // namespace

void add_lora_cases(ninfer::test::OpSuite& suite) {
    suite.add("lora_add/decode_mixed_multi_adapter", [] {
        const std::vector<AdapterSpec> specs{
            make_spec(32, 2048, 8192, 1.0f, 101u),
            make_spec(16, 2048, 8192, 0.5f, 201u),
        };
        return run_lora_add_case("lora_add decode mixed [8192,8]", 2048, 8192, 8, specs,
                                 {1, 0, 2, 1}, {}, 2, 11u);
    }, {{"execution", "eager"}});

    suite.add("lora_add/packed_prefill_large_cols", [] {
        const std::vector<AdapterSpec> specs{
            make_spec(32, 2048, 4096, 1.0f, 301u),
            make_spec(32, 2048, 4096, 2.0f, 401u),
        };
        std::vector<std::int32_t> tok(64);
        for (int i = 0; i < 64; ++i) tok[i] = i < 20 ? 0 : i < 40 ? 1 : i < 56 ? 2 : -1;
        tok[62] = 5; // out-of-range row
        return run_lora_add_case("lora_add packed prefill [4096,64]", 2048, 4096, 64, specs,
                                 {2, 0, 1}, tok, 1, 21u);
    }, {{"execution", "eager"}});

    suite.add("lora_add/strided_shared_gate_up", [] { return run_strided_shared_gate_up_case(); },
              {{"execution", "eager"}});

    suite.add("lora_add_split_and_scaled_add", [] { return run_split_and_scaled_add_case(); },
              {{"execution", "eager"}});
}
