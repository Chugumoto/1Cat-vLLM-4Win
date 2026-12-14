#!/usr/bin/env python3
"""Convert JMNI Hybrid MXFP8 dense linears to ModelOpt per-tensor FP8 E4M3.

Keeps NVFP4 experts, FP8 PLE, and calibrated QSA k_scale/v_scale. Rewrites
hf_quant_config so 1Cat ModelOpt mixed-precision accepts the attention
projections on SM70 (TurboMind FP8 W8A16 path).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from safetensors import safe_open

E4M3_MAX = 448.0
MX_BLOCK = 32


def dequant_mxfp8(weight: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    if weight.ndim != 2 or scale_u8.ndim != 2:
        raise ValueError(f"bad MXFP8 shapes weight={tuple(weight.shape)} scale={tuple(scale_u8.shape)}")
    out_f, in_f = weight.shape
    if scale_u8.shape != (out_f, in_f // MX_BLOCK) or in_f % MX_BLOCK != 0:
        raise ValueError(
            f"MXFP8 scale mismatch weight={tuple(weight.shape)} scale={tuple(scale_u8.shape)}"
        )
    blocks = weight.to(torch.float32).view(out_f, in_f // MX_BLOCK, MX_BLOCK)
    scales = torch.exp2(scale_u8.to(torch.float32) - 127.0).unsqueeze(-1)
    return (blocks * scales).reshape(out_f, in_f)


def requant_modelopt_fp8(dequant: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    amax = dequant.detach().abs().max().clamp(min=1e-12)
    weight_scale = (amax / E4M3_MAX).to(torch.float32)
    quant = (dequant / weight_scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    # SM70 TurboMind path discards input_scale after load (W8A16).
    input_scale = torch.tensor(1.0, dtype=torch.float32)
    return quant.contiguous(), weight_scale.reshape(()).contiguous(), input_scale


def convert_shard(
    src_shard: Path,
    dst_shard: Path,
    mx_prefixes: set[str],
) -> tuple[int, int]:
    converted = 0
    copied = 0
    out: dict[str, torch.Tensor] = {}
    with safe_open(src_shard, framework="pt") as reader:
        names = list(reader.keys())
        handled_scales: set[str] = set()
        for name in names:
            if name in handled_scales:
                continue
            if name.endswith(".weight"):
                prefix = name[: -len(".weight")]
                scale_name = prefix + ".weight_scale"
                if prefix in mx_prefixes and scale_name in reader.keys():
                    weight = reader.get_tensor(name)
                    scale = reader.get_tensor(scale_name)
                    if scale.dtype == torch.uint8:
                        dq = dequant_mxfp8(weight, scale)
                        q, w_scale, in_scale = requant_modelopt_fp8(dq)
                        out[name] = q
                        out[scale_name] = w_scale
                        out[prefix + ".input_scale"] = in_scale
                        handled_scales.add(scale_name)
                        converted += 1
                        continue
            if name.endswith(".weight_scale") and name[: -len(".weight_scale")] in mx_prefixes:
                # Replaced together with weight.
                continue
            out[name] = reader.get_tensor(name)
            copied += 1
    dst_shard.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst_shard))
    return converted, copied


def _retag_mxfp8_layers(layers: dict) -> int:
    changed = 0
    for info in layers.values():
        if not isinstance(info, dict):
            continue
        if str(info.get("quant_algo", "")).upper() == "MXFP8":
            info["quant_algo"] = "FP8"
            info.pop("group_size", None)
            changed += 1
    return changed


def rewrite_quant_config(src: Path, dst: Path) -> int:
    cfg = json.loads(src.read_text(encoding="utf-8"))
    layers = cfg.get("quantization", {}).get("quantized_layers", {})
    changed = _retag_mxfp8_layers(layers)
    # Keep kv_cache_quant_algo=FP8 so calibrated QSA scales remain meaningful.
    dst.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return changed


def rewrite_model_config(src: Path, dst: Path) -> int:
    """Retag MXFP8 entries inside config.json quantization_config if present."""
    cfg = json.loads(src.read_text(encoding="utf-8"))
    qc = cfg.get("quantization_config")
    changed = 0
    if isinstance(qc, dict):
        layers = qc.get("quantized_layers")
        if isinstance(layers, dict):
            changed = _retag_mxfp8_layers(layers)
        # Some ModelOpt dumps also mirror algos under config_groups.
        groups = qc.get("config_groups")
        if isinstance(groups, dict):
            blob = json.dumps(groups)
            if "MXFP8" in blob:
                groups_s = blob.replace('"MXFP8"', '"FP8"').replace("'MXFP8'", "'FP8'")
                qc["config_groups"] = json.loads(groups_s)
                changed += blob.count("MXFP8")
    dst.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return changed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src",
        type=Path,
        default=Path(r"E:\hf-cache\hub\models--JMNI-Labs--Qwen4-35B-A3B-NVFP4-Hybrid\manual"),
    )
    ap.add_argument(
        "--dst",
        type=Path,
        default=Path(
            r"E:\hf-cache\hub\models--JMNI-Labs--Qwen4-35B-A3B-NVFP4-Hybrid-FP8E4M3\manual"
        ),
    )
    args = ap.parse_args()
    src: Path = args.src
    dst: Path = args.dst
    if not (src / "hf_quant_config.json").is_file():
        print(f"missing quant config under {src}", file=sys.stderr)
        return 1

    dst.mkdir(parents=True, exist_ok=True)
    quant = json.loads((src / "hf_quant_config.json").read_text(encoding="utf-8"))
    mx_prefixes = {
        key
        for key, info in quant.get("quantization", {}).get("quantized_layers", {}).items()
        if str(info.get("quant_algo", "")).upper() == "MXFP8"
    }
    print(f"MXFP8 layers to convert: {len(mx_prefixes)}")
    print(f"DST={dst}")

    # Copy sidecar files first (except shards / quant config / index rewritten later).
    skip_names = {p.name for p in src.glob("model-*.safetensors")}
    skip_names.update({"hf_quant_config.json", "model.safetensors.index.json"})
    for path in src.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(src)
        if path.name in skip_names and path.parent == src:
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.stat().st_size != path.stat().st_size:
            shutil.copy2(path, target)

    total_conv = 0
    shards = sorted(src.glob("model-*.safetensors"))
    weight_map: dict[str, str] = {}
    for shard in shards:
        print(f"CONVERT {shard.name} ...", flush=True)
        conv, copied = convert_shard(shard, dst / shard.name, mx_prefixes)
        total_conv += conv
        print(f"  converted_linears={conv} other_tensors={copied}", flush=True)
        with safe_open(dst / shard.name, framework="pt") as reader:
            for name in reader.keys():
                weight_map[name] = shard.name

    index = {"metadata": {"total_size": sum((dst / s).stat().st_size for s in weight_map.values() if False)}}
    # Rebuild index like HF: metadata.total_size + weight_map
    total_size = sum((dst / name).stat().st_size for name in {weight_map[k] for k in weight_map})
    # total_size should be sum of tensor nbytes approx; HF uses exact. Use file sizes of shards.
    total_size = sum(p.stat().st_size for p in dst.glob("model-*.safetensors"))
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    n = rewrite_quant_config(src / "hf_quant_config.json", dst / "hf_quant_config.json")
    n_cfg = rewrite_model_config(src / "config.json", dst / "config.json")
    print(
        f"DONE converted_linears={total_conv} "
        f"quant_entries_retagged={n} config_json_retagged={n_cfg}"
    )
    if total_conv != len(mx_prefixes):
        print(
            f"WARNING: expected {len(mx_prefixes)} conversions, got {total_conv}",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
