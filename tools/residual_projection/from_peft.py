"""Convert a projection-form PEFT LoRA adapter into a NInfer residual projection file.

Some adapters, such as abliteration adapters, do not hold a learned update. They hold the
exact low-rank form of one edit that is applied to every residual writer of a layer:
``W' = W - s * B @ B.T @ W``, with ``B`` an orthonormal ``[hidden, rank]`` basis. PEFT
stores it as ``lora_B = -s * B`` and ``lora_A = B.T @ W``. Because every writer of a
layer shares ``B``, the edit equals ``y <- y - s * B @ (B.T @ y)`` on the layer's
sublayer outputs. NInfer applies that form at run time with ``--residual-projection``.

This tool checks that the adapter has that form, using only the adapter:
  * within each layer, every writer's scaled ``lora_B`` block has Gram matrix ``s^2 * I``
    with one shared ``s``;
  * all those blocks span the same ``rank``-dimensional subspace.
It cannot check ``lora_A = B.T @ W`` without the base weights; that relation is the
adapter's published contract. Test the result's behaviour before you rely on it.

Output format, little-endian:
  "NIRPROJ1", u32 hidden, u32 rank, u32 entries,
  entries x { u32 layer, f32 strength, f32 basis[rank][hidden] }

Usage:
  python -m tools.residual_projection.from_peft ADAPTER_DIR OUT.nirproj
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import struct

import numpy as np

MAGIC = b"NIRPROJ1"
LAYER = re.compile(r"\.layers\.(\d+)\.")
DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        header_size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_size))
        base = 8 + header_size
        out = {}
        for name, info in header.items():
            if name == "__metadata__" or "lora_B" not in name:
                continue
            dtype = info["dtype"]
            if dtype not in DTYPES:
                raise ValueError(f"{name}: unsupported dtype {dtype}")
            begin, end = info["data_offsets"]
            f.seek(base + begin)
            raw = np.frombuffer(f.read(end - begin), dtype=DTYPES[dtype])
            if dtype == "BF16":
                raw = (raw.astype(np.uint32) << 16).view(np.float32)
            out[name] = raw.astype(np.float64).reshape(info["shape"])
        return out


def lora_scaling(config: dict) -> float:
    for key in ("use_dora", "use_qalora", "use_bdlora"):
        if config.get(key):
            raise ValueError(f"adapter uses {key}; only plain LoRA has the projection form")
    if config.get("rank_pattern") or config.get("alpha_pattern"):
        raise ValueError("per-module rank or alpha patterns are not supported")
    rank, alpha = int(config["r"]), float(config["lora_alpha"])
    return alpha / math.sqrt(rank) if config.get("use_rslora") else alpha / rank


def layer_projection(name_blocks: list[tuple[str, np.ndarray]], rank: int, tolerance: float):
    """Returns (strength, basis[rank][hidden]) for one layer's scaled lora_B blocks."""
    strengths = []
    for name, block in name_blocks:
        gram = block.T @ block
        s2 = float(np.mean(np.diag(gram)))
        if s2 <= 0 or np.max(np.abs(gram - s2 * np.eye(rank))) > tolerance * s2:
            raise ValueError(f"{name}: lora_B block is not a scaled orthonormal basis")
        strengths.append(math.sqrt(s2))
    strength = strengths[0]
    if max(abs(s - strength) for s in strengths) > tolerance * strength:
        raise ValueError(f"writers of one layer disagree on strength: {min(strengths)}..{max(strengths)}")

    columns = np.concatenate([block for _, block in name_blocks], axis=1)
    left, singular, _ = np.linalg.svd(columns, full_matrices=False)
    if singular[rank:].size and singular[rank] > tolerance * singular[0]:
        raise ValueError(
            f"writers of one layer span more than {rank} dimensions "
            f"(singular value {rank}: {singular[rank] / singular[0]:.3g} of the largest)"
        )
    # lora_B = -s * B; the sign of B does not change B @ B.T.
    return strength, left[:, :rank].T.copy()


def convert(adapter: Path, output: Path, tolerance: float) -> list[tuple[int, float]]:
    config = json.loads((adapter / "adapter_config.json").read_text())
    rank = int(config["r"])
    if not 1 <= rank <= 4:
        raise ValueError(f"rank {rank} is outside the supported 1..4")
    scaling = lora_scaling(config)
    tensors = read_safetensors(adapter / "adapter_model.safetensors")
    if not tensors:
        raise ValueError("adapter holds no lora_B tensors")

    by_layer: dict[int, list[tuple[str, np.ndarray]]] = {}
    hidden = None
    for name, value in sorted(tensors.items()):
        match = LAYER.search(name)
        if not match or value.ndim != 2 or value.shape[1] % rank:
            raise ValueError(f"{name}: unexpected name or shape {value.shape}")
        if hidden is None:
            hidden = value.shape[0]
        if value.shape[0] != hidden:
            raise ValueError(f"{name}: output width {value.shape[0]} != {hidden}")
        scaled = value * scaling
        blocks = by_layer.setdefault(int(match.group(1)), [])
        # PEFT stores a fused expert parameter rank-major: column j * experts + e.
        experts = value.shape[1] // rank
        for e in range(experts):
            blocks.append((f"{name}[{e}]", scaled[:, e::experts]))

    entries = []
    payload = bytearray(MAGIC + struct.pack("<III", hidden, rank, len(by_layer)))
    for layer in sorted(by_layer):
        strength, basis = layer_projection(by_layer[layer], rank, tolerance)
        payload += struct.pack("<If", layer, strength)
        payload += basis.astype("<f4").tobytes()
        entries.append((layer, strength))
    output.write_bytes(payload)
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("adapter", type=Path, help="PEFT adapter directory")
    parser.add_argument("output", type=Path, help="residual projection file to write")
    parser.add_argument("--tolerance", type=float, default=1e-4,
                        help="relative tolerance of the form checks (default: 1e-4)")
    args = parser.parse_args()
    entries = convert(args.adapter, args.output, args.tolerance)
    layers = [layer for layer, _ in entries]
    strengths = sorted({round(s, 6) for _, s in entries})
    print(f"wrote {args.output}: {len(entries)} layers {layers[0]}..{layers[-1]}, strength {strengths}")


if __name__ == "__main__":
    main()
