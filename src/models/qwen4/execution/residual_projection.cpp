#include "models/qwen4/execution/residual_projection.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen4::execution {
namespace {

constexpr char kMagic[8]          = {'N', 'I', 'R', 'P', 'R', 'O', 'J', '1'};
constexpr std::uint32_t kMaxRank  = 4;
constexpr float kMaxStrength      = 4.0F;
constexpr double kGramTolerance   = 1e-3;

[[noreturn]] void invalid(const std::filesystem::path& path, const std::string& message) {
    throw std::invalid_argument("residual projection " + path.string() + ": " + message);
}

class Reader {
public:
    Reader(const std::filesystem::path& path, std::vector<char> bytes)
        : path_(path), bytes_(std::move(bytes)) {}

    void read(void* destination, std::size_t count) {
        if (count > bytes_.size() - offset_) invalid(path_, "file is truncated");
        std::memcpy(destination, bytes_.data() + offset_, count);
        offset_ += count;
    }

    std::uint32_t u32() {
        std::uint32_t value = 0;
        read(&value, sizeof(value));
        return value;
    }

    float f32() {
        float value = 0.0F;
        read(&value, sizeof(value));
        return value;
    }

    [[nodiscard]] bool done() const noexcept { return offset_ == bytes_.size(); }
private:
    const std::filesystem::path& path_;
    std::vector<char> bytes_;
    std::size_t offset_ = 0;
};

} // namespace

ResidualProjection load_residual_projection(const std::filesystem::path& path, std::uint32_t hidden,
                                            std::uint32_t main_layers, Device device) {
    std::ifstream file(path, std::ios::binary);
    if (!file) invalid(path, "cannot open the file");
    std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    Reader reader(path, std::move(bytes));

    char magic[sizeof(kMagic)];
    reader.read(magic, sizeof(magic));
    if (std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) invalid(path, "bad magic");
    const auto file_hidden = reader.u32();
    const auto rank        = reader.u32();
    const auto entries     = reader.u32();
    if (file_hidden != hidden)
        invalid(path, "hidden size " + std::to_string(file_hidden) + " does not match the model (" +
                          std::to_string(hidden) + ")");
    if (rank < 1 || rank > kMaxRank) invalid(path, "rank must be in 1..4");
    if (entries < 1 || entries > main_layers) invalid(path, "entry count is out of range");

    const std::size_t floats = std::size_t(rank) * hidden;
    std::vector<float> host(floats * entries);
    std::vector<std::uint32_t> indices(entries);
    std::vector<float> strengths(entries);
    std::vector<bool> seen(main_layers, false);
    for (std::uint32_t e = 0; e < entries; ++e) {
        indices[e]   = reader.u32();
        strengths[e] = reader.f32();
        float* basis = host.data() + e * floats;
        reader.read(basis, floats * sizeof(float));
        if (indices[e] >= main_layers)
            invalid(path, "layer " + std::to_string(indices[e]) + " is outside the Main stack");
        if (seen[indices[e]]) invalid(path, "layer " + std::to_string(indices[e]) + " repeats");
        seen[indices[e]] = true;
        if (!std::isfinite(strengths[e]) || std::fabs(strengths[e]) > kMaxStrength)
            invalid(path, "strength must be finite and within [-4, 4]");
        for (std::size_t i = 0; i < floats; ++i)
            if (!std::isfinite(basis[i])) invalid(path, "basis contains a non-finite value");
        for (std::uint32_t a = 0; a < rank; ++a)
            for (std::uint32_t b = 0; b < rank; ++b) {
                double dot = 0.0;
                for (std::uint32_t i = 0; i < hidden; ++i)
                    dot += double(basis[a * hidden + i]) * double(basis[b * hidden + i]);
                if (std::fabs(dot - (a == b ? 1.0 : 0.0)) > kGramTolerance)
                    invalid(path, "basis of layer " + std::to_string(indices[e]) +
                                      " is not orthonormal");
            }
    }
    if (!reader.done()) invalid(path, "trailing bytes after the last entry");

    ResidualProjection out;
    out.storage = DeviceBuffer(device, host.size() * sizeof(float));
    out.storage.copy_from_host(host.data(), host.size() * sizeof(float));
    out.layers.resize(main_layers);
    for (std::uint32_t e = 0; e < entries; ++e) {
        auto* data = static_cast<float*>(out.storage.data()) + e * floats;
        out.layers[indices[e]] =
            ResidualProjection::Layer{Tensor(data, device, DType::FP32,
                                             {static_cast<std::int32_t>(hidden),
                                              static_cast<std::int32_t>(rank)}),
                                      strengths[e]};
    }
    return out;
}

} // namespace ninfer::models::qwen4::execution
