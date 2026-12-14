"""Convert Qwen4 dense LoRA adapters (pilot_lora_v1 or standard PEFT) to NIRLORA1."""

from __future__ import annotations

import argparse
from array import array
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import sys
from typing import Dict, Iterable, List, Optional, Tuple


MAGIC = b"NIRLORA1"
VERSION = 1
DTYPE_BF16 = 0
HEADER_FMT = "<8sIIIIII"
ENTRY_FMT = "<IHHIIIf"

# Target enum matching src/models/qwen4/execution/lora.h / NIRLORA1 spec.
TARGET_ENUM: Dict[str, int] = {
    "linear_attn.in_proj_qkv": 0,
    "linear_attn.in_proj_z": 1,
    "linear_attn.out_proj": 2,
    "self_attn.q_proj": 3,
    "self_attn.k_proj": 4,
    "self_attn.v_proj": 5,
    "self_attn.o_proj": 6,
    "mlp.shared_expert.gate_proj": 7,
    "mlp.shared_expert.up_proj": 8,
    "mlp.shared_expert.down_proj": 9,
}

TARGET_NAMES: Dict[int, str] = {v: k for k, v in TARGET_ENUM.items()}


@dataclass(frozen=True)
class SafetensorsEntry:
    dtype: str
    shape: Tuple[int, ...]
    data_offsets: Tuple[int, int]


def _f32_bytes_to_bf16_u16(raw: bytes) -> array:
    src = array("I")
    src.frombytes(raw)
    if sys.byteorder != "little":
        src.byteswap()
    out = array("H", [0]) * len(src)
    for i, u in enumerate(src):
        if (u & 0x7F800000) == 0x7F800000:
            raise ValueError("non-finite float32 weight encountered")
        bias = 0x7FFF + ((u >> 16) & 1)
        bf = ((u + bias) >> 16) & 0xFFFF
        if (bf & 0x7F80) == 0x7F80:
            raise ValueError("float32 weight overflows BF16 to non-finite")
        out[i] = bf
    return out


def _f16_bytes_to_bf16_u16(raw: bytes) -> array:
    count = len(raw) // 2
    out = array("H", [0]) * count
    for i, (val,) in enumerate(struct.iter_unpack("<e", raw)):
        if not math.isfinite(val):
            raise ValueError("non-finite float16 weight encountered")
        (u,) = struct.unpack("<I", struct.pack("<f", val))
        bias = 0x7FFF + ((u >> 16) & 1)
        out[i] = ((u + bias) >> 16) & 0xFFFF
    return out


def _bf16_bytes_to_bf16_u16(raw: bytes) -> array:
    out = array("H")
    out.frombytes(raw)
    if sys.byteorder != "little":
        out.byteswap()
    # Fast scan for Inf/NaN in BF16 (exponent bits 0x7F80 all ones).
    for w in out:
        if (w & 0x7F80) == 0x7F80:
            raise ValueError("non-finite BF16 weight encountered")
    return out


def _read_bf16_matrix(
    f, data_base: int, entry: SafetensorsEntry, expected_ndim: int = 2
) -> Tuple[array, Tuple[int, int]]:
    if len(entry.shape) != expected_ndim:
        raise ValueError(f"expected {expected_ndim}D tensor, got shape {entry.shape}")
    rows, cols = int(entry.shape[0]), int(entry.shape[1])
    begin, end = entry.data_offsets
    f.seek(data_base + begin)
    raw = f.read(end - begin)
    if len(raw) != end - begin:
        raise ValueError("truncated safetensors payload")
    if entry.dtype == "BF16":
        arr = _bf16_bytes_to_bf16_u16(raw)
    elif entry.dtype == "F32":
        arr = _f32_bytes_to_bf16_u16(raw)
    elif entry.dtype == "F16":
        arr = _f16_bytes_to_bf16_u16(raw)
    else:
        raise ValueError(f"unsupported tensor dtype {entry.dtype!r}")
    if len(arr) != rows * cols:
        raise ValueError(f"tensor byte length mismatch for shape {entry.shape}")
    return arr, (rows, cols)


def _transpose_u16(src: array, rows: int, cols: int) -> array:
    out = array("H", [0]) * (rows * cols)
    for c in range(cols):
        out[c * rows : (c + 1) * rows] = src[c::cols]
    return out


def _deinterleave_q_proj_b(b: array, out_features: int, rank: int, head_dim: int) -> array:
    if out_features % (2 * head_dim) != 0:
        raise ValueError(
            f"self_attn.q_proj out_features={out_features} is not divisible by 2*head_dim={2 * head_dim}"
        )
    heads = out_features // (2 * head_dim)
    chunk = head_dim * rank
    half_elems = heads * chunk
    out = array("H", [0]) * (out_features * rank)
    for j in range(heads):
        q_off = j * chunk
        g_off = half_elems + j * chunk
        src_q = (2 * j) * chunk
        src_g = (2 * j + 1) * chunk
        out[q_off : q_off + chunk] = b[src_q : src_q + chunk]
        out[g_off : g_off + chunk] = b[src_g : src_g + chunk]
    return out


def _strip_module_prefix(name: str) -> str:
    for prefix in ("base_model.model.", "model.language_model.", "model."):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    return name


def _parse_tensor_name(name: str) -> Tuple[int, str, str]:
    stripped = _strip_module_prefix(name)
    if not stripped.startswith("layers."):
        raise ValueError(f"unsupported LoRA tensor name (expected layers.<L>.*): {name!r}")
    rest = stripped[len("layers.") :]
    dot = rest.find(".")
    if dot <= 0:
        raise ValueError(f"invalid layer index in LoRA tensor name: {name!r}")
    layer = int(rest[:dot])
    tail = rest[dot + 1 :]
    for ab in ("lora_A", "lora_B"):
        for suffix in (f".{ab}.weight", f".{ab}.default.weight", f".{ab}"):
            if tail.endswith(suffix):
                mod = tail[: -len(suffix)]
                if mod not in TARGET_ENUM:
                    raise ValueError(f"unsupported LoRA target module {mod!r} (from {name!r})")
                return layer, mod, ab
    raise ValueError(f"unrecognized LoRA tensor suffix in {name!r}")


def _resolve_input_paths(
    input_path: Path, config_path: Optional[Path]
) -> Tuple[Path, Optional[Path]]:
    if input_path.is_dir():
        st_path = input_path / "adapter_model.safetensors"
        if not st_path.is_file():
            raise FileNotFoundError(f"missing {st_path}")
        cfg_path = config_path or (input_path / "adapter_config.json")
        if not cfg_path.is_file():
            cfg_path = None
        return st_path, cfg_path
    if not input_path.is_file():
        raise FileNotFoundError(f"missing {input_path}")
    cfg_path = config_path
    if cfg_path is None:
        sibling = input_path.parent / "adapter_config.json"
        if sibling.is_file():
            cfg_path = sibling
    return input_path, cfg_path


def _load_safetensors_header(f) -> Tuple[dict, int]:
    hdr_len_bytes = f.read(8)
    if len(hdr_len_bytes) != 8:
        raise ValueError("invalid safetensors file: truncated header length")
    (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
    hdr_raw = f.read(hdr_len)
    if len(hdr_raw) != hdr_len:
        raise ValueError("invalid safetensors file: truncated header JSON")
    return json.loads(hdr_raw.decode("utf-8")), 8 + hdr_len


def _match_pattern(pattern_map: dict, mod_name: str, layer: int) -> Optional[float]:
    if not pattern_map:
        return None
    candidates = (
        f"layers.{layer}.{mod_name}",
        f"model.layers.{layer}.{mod_name}",
        mod_name,
    )
    for key in candidates:
        if key in pattern_map:
            return pattern_map[key]
    for k, v in pattern_map.items():
        if k.endswith(f"layers.{layer}.{mod_name}") or k == mod_name:
            return v
    return None


def convert_safetensors_to_nirlora(
    input_path: Path,
    output_path: Optional[Path],
    config_path: Optional[Path] = None,
    head_dim: int = 256,
    num_layers_override: Optional[int] = None,
) -> dict:
    if head_dim <= 0:
        raise ValueError("head_dim must be positive")
    st_path, resolved_cfg = _resolve_input_paths(input_path, config_path)

    with st_path.open("rb") as f:
        header, data_base = _load_safetensors_header(f)
        metadata = header.pop("__metadata__", {}) or {}
        fmt = metadata.get("format")

        fan_in_fan_out = False
        use_rslora = False
        rank_pattern: dict = {}
        alpha_pattern: dict = {}
        default_rank: Optional[int] = None
        default_alpha: Optional[float] = None

        if fmt == "pilot_lora_v1":
            if "rank" not in metadata or "alpha" not in metadata:
                raise ValueError("pilot_lora_v1 metadata missing rank or alpha")
            default_rank = int(metadata["rank"])
            default_alpha = float(metadata["alpha"])
        else:
            if resolved_cfg is None:
                raise ValueError(
                    "standard PEFT LoRA requires adapter_config.json (or --config)"
                )
            cfg = json.loads(resolved_cfg.read_text(encoding="utf-8"))
            for unsupported in ("use_dora", "use_qalora", "use_bdlora"):
                if cfg.get(unsupported):
                    raise ValueError(f"unsupported PEFT option {unsupported}=true")
            default_rank = int(cfg["r"])
            default_alpha = float(cfg["lora_alpha"])
            use_rslora = bool(cfg.get("use_rslora", False))
            fan_in_fan_out = bool(cfg.get("fan_in_fan_out", False))
            rank_pattern = cfg.get("rank_pattern") or {}
            alpha_pattern = cfg.get("alpha_pattern") or {}

        grouped: Dict[Tuple[int, str], Dict[str, SafetensorsEntry]] = {}
        for name, raw_entry in header.items():
            layer, mod, ab = _parse_tensor_name(name)
            entry = SafetensorsEntry(
                dtype=raw_entry["dtype"],
                shape=tuple(int(x) for x in raw_entry["shape"]),
                data_offsets=(int(raw_entry["data_offsets"][0]), int(raw_entry["data_offsets"][1])),
            )
            slot = grouped.setdefault((layer, mod), {})
            if ab in slot:
                raise ValueError(f"duplicate {ab} for layer {layer} {mod}")
            slot[ab] = entry

        if not grouped:
            raise ValueError("no supported LoRA tensors found")

        hidden_size: Optional[int] = None
        max_layer = -1
        max_rank = 0
        encoded_entries: List[Tuple[int, int, int, int, int, float, array, array]] = []

        for (layer, mod), pair in sorted(grouped.items(), key=lambda kv: (kv[0][0], TARGET_ENUM[kv[0][1]])):
            if "lora_A" not in pair or "lora_B" not in pair:
                raise ValueError(f"incomplete lora_A/lora_B pair for layer {layer} {mod}")
            a_arr, a_shape = _read_bf16_matrix(f, data_base, pair["lora_A"])
            b_arr, b_shape = _read_bf16_matrix(f, data_base, pair["lora_B"])

            if fan_in_fan_out:
                a_arr = _transpose_u16(a_arr, a_shape[0], a_shape[1])
                a_shape = (a_shape[1], a_shape[0])
                b_arr = _transpose_u16(b_arr, b_shape[0], b_shape[1])
                b_shape = (b_shape[1], b_shape[0])

            rank_a, in_features = a_shape
            out_features, rank_b = b_shape
            if rank_a != rank_b or rank_a <= 0 or rank_a > 256:
                raise ValueError(
                    f"invalid rank match for layer {layer} {mod}: A={a_shape}, B={b_shape}"
                )
            rank = rank_a

            mod_rank_ov = _match_pattern(rank_pattern, mod, layer)
            if mod_rank_ov is not None and int(mod_rank_ov) != rank:
                raise ValueError(
                    f"rank_pattern mismatch for layer {layer} {mod}: expected {int(mod_rank_ov)}, got {rank}"
                )
            mod_alpha_ov = _match_pattern(alpha_pattern, mod, layer)
            alpha = float(mod_alpha_ov) if mod_alpha_ov is not None else float(default_alpha)
            if not math.isfinite(alpha):
                raise ValueError(f"non-finite alpha for layer {layer} {mod}")
            scale = alpha / math.sqrt(rank) if use_rslora else alpha / float(rank)

            # Infer and verify model hidden_size consistency across modules.
            if mod in (
                "linear_attn.in_proj_qkv",
                "linear_attn.in_proj_z",
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "mlp.shared_expert.gate_proj",
                "mlp.shared_expert.up_proj",
            ):
                inferred_h = in_features
            else:
                inferred_h = out_features
            if hidden_size is None:
                hidden_size = inferred_h
            elif hidden_size != inferred_h:
                raise ValueError(
                    f"inconsistent hidden_size for layer {layer} {mod}: {inferred_h} vs {hidden_size}"
                )

            if mod == "self_attn.q_proj":
                b_arr = _deinterleave_q_proj_b(b_arr, out_features, rank, head_dim)

            b_t_arr = _transpose_u16(b_arr, out_features, rank)
            if sys.byteorder != "little":
                a_arr.byteswap()
                b_t_arr.byteswap()

            max_layer = max(max_layer, layer)
            max_rank = max(max_rank, rank)
            encoded_entries.append(
                (layer, TARGET_ENUM[mod], rank, in_features, out_features, scale, a_arr, b_t_arr)
            )

    assert hidden_size is not None
    num_layers = num_layers_override if num_layers_override is not None else (max_layer + 1)
    if num_layers <= max_layer:
        raise ValueError(f"--num-layers {num_layers} must exceed max layer index {max_layer}")

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("wb") as out_f:
            out_f.write(
                struct.pack(
                    HEADER_FMT,
                    MAGIC,
                    VERSION,
                    hidden_size,
                    num_layers,
                    max_rank,
                    len(encoded_entries),
                    0,
                )
            )
            for layer, target, rank, in_f, out_f_dim, scale, a_arr, b_t_arr in encoded_entries:
                out_f.write(
                    struct.pack(
                        ENTRY_FMT,
                        layer,
                        target,
                        DTYPE_BF16,
                        rank,
                        in_f,
                        out_f_dim,
                        scale,
                    )
                )
                out_f.write(a_arr.tobytes())
                out_f.write(b_t_arr.tobytes())

    return {
        "format": fmt or "peft",
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "max_rank": max_rank,
        "entry_count": len(encoded_entries),
    }


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert Qwen4 dense LoRA adapters (pilot_lora_v1 or PEFT) to NIRLORA1."
    )
    parser.add_argument("input_path", type=Path, help="Safetensors file or PEFT adapter directory")
    parser.add_argument("output_path", type=Path, help="Output .nirlora file")
    parser.add_argument("--config", type=Path, default=None, help="Optional adapter_config.json path")
    parser.add_argument("--head-dim", type=int, default=256, help="Attention head_dim (default: 256)")
    parser.add_argument(
        "--num-layers",
        type=int,
        default=None,
        help="Optional model layer count override (default: max_layer + 1)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    summary = convert_safetensors_to_nirlora(
        args.input_path,
        args.output_path,
        config_path=args.config,
        head_dim=args.head_dim,
        num_layers_override=args.num_layers,
    )
    print(
        f"wrote {args.output_path}: format={summary['format']} "
        f"hidden_size={summary['hidden_size']} num_layers={summary['num_layers']} "
        f"max_rank={summary['max_rank']} entries={summary['entry_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
