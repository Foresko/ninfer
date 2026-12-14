#include "models/qwen4/execution/lora.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace ninfer::models::qwen4::execution {
namespace {

constexpr char kLoraMagic[8]      = {'N', 'I', 'R', 'L', 'O', 'R', 'A', '1'};
constexpr std::uint32_t kVersion  = 1;
constexpr std::uint16_t kBf16Type = 0;
constexpr std::size_t kAlignment  = 16;

struct FileHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t hidden_size;
    std::uint32_t num_layers;
    std::uint32_t max_rank;
    std::uint32_t entry_count;
    std::uint32_t flags;
};

struct EntryHeader {
    std::uint32_t layer;
    std::uint16_t target;
    std::uint16_t dtype;
    std::uint32_t rank;
    std::uint32_t in_features;
    std::uint32_t out_features;
    float scale;
};

static_assert(sizeof(FileHeader) == 32);
static_assert(sizeof(EntryHeader) == 24);

template <class T>
void read_exact(std::ifstream& in, T* destination, std::size_t count,
                const std::filesystem::path& path) {
    const auto bytes = count * sizeof(T);
    if (bytes == 0) return;
    in.read(reinterpret_cast<char*>(destination), static_cast<std::streamsize>(bytes));
    if (!in) throw std::invalid_argument("truncated NIRLORA1 file: " + path.string());
}

std::pair<std::int32_t, std::int32_t> expected_shape(const TextConfig& text, std::uint32_t layer,
                                                     LoraTarget target) {
    const auto hidden = static_cast<std::int32_t>(text.hidden);
    const auto kind   = text.layers[layer].mixer;
    switch (target) {
    case LoraTarget::GdnInProjQkv:
        if (kind != MixerKind::Gdn)
            throw std::invalid_argument("GDN LoRA target on non-GDN Qwen4 layer");
        return {hidden, static_cast<std::int32_t>(text.gdn.conv_channels())};
    case LoraTarget::GdnInProjZ:
        if (kind != MixerKind::Gdn)
            throw std::invalid_argument("GDN LoRA target on non-GDN Qwen4 layer");
        return {hidden, static_cast<std::int32_t>(text.gdn.value_width())};
    case LoraTarget::GdnOutProj:
        if (kind != MixerKind::Gdn)
            throw std::invalid_argument("GDN LoRA target on non-GDN Qwen4 layer");
        return {static_cast<std::int32_t>(text.gdn.value_width()), hidden};
    case LoraTarget::QsaQProj:
        if (kind != MixerKind::Qsa)
            throw std::invalid_argument("QSA LoRA target on non-QSA Qwen4 layer");
        return {hidden, static_cast<std::int32_t>(2 * text.qsa.query_width())};
    case LoraTarget::QsaKProj:
    case LoraTarget::QsaVProj:
        if (kind != MixerKind::Qsa)
            throw std::invalid_argument("QSA LoRA target on non-QSA Qwen4 layer");
        return {hidden, static_cast<std::int32_t>(text.qsa.kv_width())};
    case LoraTarget::QsaOProj:
        if (kind != MixerKind::Qsa)
            throw std::invalid_argument("QSA LoRA target on non-QSA Qwen4 layer");
        return {static_cast<std::int32_t>(text.qsa.query_width()), hidden};
    case LoraTarget::SharedGate:
    case LoraTarget::SharedUp:
        if (!text.is_moe())
            throw std::invalid_argument("MoE shared_expert LoRA target on dense Qwen4 model");
        return {hidden, static_cast<std::int32_t>(text.moe_ffn().shared_intermediate)};
    case LoraTarget::SharedDown:
        if (!text.is_moe())
            throw std::invalid_argument("MoE shared_expert LoRA target on dense Qwen4 model");
        return {static_cast<std::int32_t>(text.moe_ffn().shared_intermediate), hidden};
    case LoraTarget::Count:
        break;
    }
    throw std::invalid_argument("invalid NIRLORA1 target enum");
}

std::size_t align_up(std::size_t value) noexcept {
    return (value + (kAlignment - 1)) & ~(kAlignment - 1);
}

void validate_finite_bf16(const std::vector<std::uint16_t>& words,
                          const std::filesystem::path& path) {
    for (const auto bits : words) {
        if ((bits & 0x7F80U) == 0x7F80U)
            throw std::invalid_argument("NIRLORA1 contains non-finite BF16 weight in " +
                                        path.string());
    }
}

struct ParsedEntry {
    EntryHeader header{};
    std::size_t a_offset = 0;
    std::size_t b_offset = 0;
    std::size_t a_bytes  = 0;
    std::size_t b_bytes  = 0;
};

} // namespace

LoraAdapterSet load_lora_adapters(std::span<const std::filesystem::path> paths,
                                  const TextConfig& text, Device device) {
    LoraAdapterSet result;
    if (paths.empty()) return result;
    if (paths.size() > ops::kMaxLoraAdapters) {
        throw std::invalid_argument("at most " + std::to_string(ops::kMaxLoraAdapters) +
                                    " LoRA adapters are supported");
    }

    const std::size_t adapter_count = paths.size();
    result.layers.resize(text.layers.size());
    result.storage.reserve(adapter_count);

    for (std::size_t layer = 0; layer < text.layers.size(); ++layer) {
        for (std::uint16_t t = 0; t < static_cast<std::uint16_t>(LoraTarget::Count); ++t) {
            const auto target = static_cast<LoraTarget>(t);
            const bool valid  = (target <= LoraTarget::GdnOutProj &&
                                 text.layers[layer].mixer == MixerKind::Gdn) ||
                                (target >= LoraTarget::QsaQProj && target <= LoraTarget::QsaOProj &&
                                 text.layers[layer].mixer == MixerKind::Qsa) ||
                                (target >= LoraTarget::SharedGate && text.is_moe());
            if (!valid) continue;
            const auto [in_f, out_f] = expected_shape(text, static_cast<std::uint32_t>(layer), target);
            auto& module        = result.layers[layer][t];
            module.in_features  = in_f;
            module.out_features = out_f;
        }
    }

    for (std::size_t adapter_idx = 0; adapter_idx < adapter_count; ++adapter_idx) {
        const auto& path = paths[adapter_idx];
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::invalid_argument("cannot open NIRLORA1 file: " + path.string());

        FileHeader header{};
        read_exact(in, &header, 1, path);
        if (std::memcmp(header.magic, kLoraMagic, sizeof(kLoraMagic)) != 0)
            throw std::invalid_argument("invalid NIRLORA1 magic in " + path.string());
        if (header.version != kVersion || header.flags != 0)
            throw std::invalid_argument("unsupported NIRLORA1 version or flags in " + path.string());
        if (header.hidden_size != text.hidden || header.num_layers != text.layers.size())
            throw std::invalid_argument("NIRLORA1 model dimensions differ from Qwen4 model in " +
                                        path.string());
        if (header.max_rank == 0 ||
            header.max_rank > static_cast<std::uint32_t>(ops::kMaxLoraRank) ||
            header.entry_count == 0)
            throw std::invalid_argument("invalid NIRLORA1 rank or entry count in " + path.string());
        result.max_rank = std::max(result.max_rank, static_cast<std::int32_t>(header.max_rank));

        std::vector<ParsedEntry> entries(header.entry_count);
        std::vector<std::uint16_t> raw_words;
        std::unordered_set<std::uint64_t> seen_keys;
        seen_keys.reserve(header.entry_count);

        std::size_t total_bytes = 0;
        for (std::uint32_t i = 0; i < header.entry_count; ++i) {
            EntryHeader eh{};
            read_exact(in, &eh, 1, path);
            if (eh.layer >= text.layers.size())
                throw std::invalid_argument("NIRLORA1 layer index out of range in " +
                                            path.string());
            if (eh.target >= static_cast<std::uint16_t>(LoraTarget::Count))
                throw std::invalid_argument("NIRLORA1 target enum out of range in " + path.string());
            if (eh.dtype != kBf16Type)
                throw std::invalid_argument("NIRLORA1 dtype must be BF16 in " + path.string());
            if (eh.rank == 0 || eh.rank > header.max_rank)
                throw std::invalid_argument("NIRLORA1 entry rank out of range in " + path.string());
            if (!std::isfinite(eh.scale))
                throw std::invalid_argument("NIRLORA1 scale must be finite in " + path.string());

            const auto target = static_cast<LoraTarget>(eh.target);
            const auto [expected_in, expected_out] = expected_shape(text, eh.layer, target);
            if (static_cast<std::int32_t>(eh.in_features) != expected_in ||
                static_cast<std::int32_t>(eh.out_features) != expected_out)
                throw std::invalid_argument("NIRLORA1 entry shape differs from Qwen4 TextConfig in " +
                                            path.string());

            const std::uint64_t key = (std::uint64_t{eh.layer} << 16U) | eh.target;
            if (!seen_keys.insert(key).second)
                throw std::invalid_argument("duplicate (layer, target) entry in NIRLORA1 file " +
                                            path.string());

            const std::size_t a_elems = std::size_t{eh.rank} * eh.in_features;
            const std::size_t b_elems = std::size_t{eh.rank} * eh.out_features;
            const std::size_t a_bytes = a_elems * sizeof(std::uint16_t);
            const std::size_t b_bytes = b_elems * sizeof(std::uint16_t);

            std::size_t a_off = align_up(total_bytes);
            std::size_t b_off = align_up(a_off + a_bytes);
            total_bytes       = b_off + b_bytes;

            entries[i] = {eh, a_off, b_off, a_bytes, b_bytes};

            const std::size_t prev = raw_words.size();
            raw_words.resize(prev + a_elems + b_elems);
            read_exact(in, raw_words.data() + prev, a_elems + b_elems, path);
        }

        if (in.peek() != std::ifstream::traits_type::eof())
            throw std::invalid_argument("trailing bytes in NIRLORA1 file " + path.string());
        validate_finite_bf16(raw_words, path);

        std::vector<std::byte> host_staging(total_bytes, std::byte{0});
        std::size_t word_cursor = 0;
        for (const auto& entry : entries) {
            const std::size_t a_cnt = entry.a_bytes / sizeof(std::uint16_t);
            const std::size_t b_cnt = entry.b_bytes / sizeof(std::uint16_t);
            std::memcpy(host_staging.data() + entry.a_offset, raw_words.data() + word_cursor,
                        entry.a_bytes);
            word_cursor += a_cnt;
            std::memcpy(host_staging.data() + entry.b_offset, raw_words.data() + word_cursor,
                        entry.b_bytes);
            word_cursor += b_cnt;
        }

        DeviceBuffer buffer(device, total_bytes);
        buffer.copy_from_host(host_staging.data(), total_bytes);
        const auto* base = static_cast<const std::byte*>(buffer.data());

        for (const auto& entry : entries) {
            const auto& eh = entry.header;
            auto& module   = result.layers[eh.layer][eh.target];
            module.count   = static_cast<std::uint32_t>(adapter_count);
            module.max_rank =
                std::max(module.max_rank, static_cast<std::int32_t>(eh.rank));
            module.adapters[adapter_idx] = ops::LoraAdapterWeight{
                .a            = base + entry.a_offset,
                .b_t          = base + entry.b_offset,
                .rank         = static_cast<std::int32_t>(eh.rank),
                .in_features  = static_cast<std::int32_t>(eh.in_features),
                .out_features = static_cast<std::int32_t>(eh.out_features),
                .scale        = eh.scale,
            };
        }

        result.storage.push_back(std::move(buffer));
    }

    return result;
}

} // namespace ninfer::models::qwen4::execution
