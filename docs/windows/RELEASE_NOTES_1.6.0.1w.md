# Windows V100/SM70 `v1.6.0.1w` — Qwen3.6 + Qwen4 Hybrid launchers

Windows packaging / serve notes on top of **1Cat-vLLM 1.6** for **1× Tesla V100-32GB**.

Version scheme (unchanged): `1.6.0w` = clean 1.6 Windows port; `1.6.0.1w` / `.2w`… = patched or docs/launcher packs on that base.

> Runtime used for the measurements: local `E:\venvs\1cat-win-1.6` (`1.6.0.1+w`). Published 1.5 wheels remain at [v1.5.0.1w](https://github.com/Chugumoto/1Cat-vLLM-4Win/releases/tag/v1.5.0.1w).

## Assets

- `vllm-1.6.0.1+w-cp312-cp312-win_amd64.whl` (PEP 440 form of **1.6.0.1w**; same bytes as `1cat_vllm-1.6.0.1+w-…`)
- `1cat_vllm-1.6.0.1+w-cp312-cp312-win_amd64.whl`
- `flash_attn_v100-1.2.0-cp312-cp312-win_amd64.whl` (unchanged from `v1.5.0.1w`)

### Install

```bat
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install flash_attn_v100-1.2.0-cp312-cp312-win_amd64.whl
pip install vllm-1.6.0.1+w-cp312-cp312-win_amd64.whl
pip install -r requirements/windows.txt
```

## What’s in `.1w`

- Interactive start scripts for Hermes / Codex on port **8005** (one model at a time on 1× V100):
  - `scripts/windows/start-Qwen3.6-35B-A3B-NVFP4-1.6.cmd` — `max_model_len=262144`, util `0.95`, tools `qwen3_xml`
  - `scripts/windows/start-Qwen4-35B-Hybrid-FP8E4M3-1.6-128k.cmd` — recommended Qwen4 row (graphs, 128k)
  - `scripts/windows/start-Qwen4-35B-Hybrid-FP8E4M3-1.6-72k.cmd` — same stack, capped at 72k
- Keep live **1.5** serve on `scripts/windows/start-Qwen3.6-35B-A3B-NVFP4.cmd` until you intentionally switch
- `scripts/windows/_convert_qwen4_hybrid_mxfp8_to_fp8e4m3.py` — MXFP8 dense → ModelOpt FP8 E4M3 for SM70 TurboMind W8A16
- Perf JSON under `docs/windows/perf_results/perf_qwen4_hybrid_fp8e4m3_1.6_*.json`
- Docs: `README.windows.md`, `PERF_GATE.md` Gate 5, this note

## Qwen4 Hybrid stack (required env)

| Knob | Value | Why |
|---|---|---|
| `VLLM_SM70_QWEN38_DUAL_COMPILE` | `0` | Avoid FULL warmup `Shape 4097` vs `(1,32)` |
| `VLLM_PLE_DISK_OFFLOAD` / `VLLM_PLE_CPU_OFFLOAD` | `1` | PLE table off GPU |
| `VLLM_SM70_QWEN38_HYBRID_PLE` | `0` | No hybrid device/host PLE shards |
| `VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS` | `0` | No MTP draft scales in this convert |
| `--enforce-eager` | **off** | Eager + any CPU offload ≈ 2.6 tok/s |
| `--cpu-offload-gb` | `0` for 128k | Not needed once util=`0.95` + graphs |
| `--gpu-memory-utilization` | `0.95` | Admits ~572k KV tokens at 128k |
| `--limit-mm-per-prompt` | `image:4` | Vision on; video off |
| Client model id | `qwen4-35b-hybrid-fp8` | Must match `--served-model-name` |

## Measured 1× V100 (2026-12-14)

Metric: decode tok/s from timings (and e2e where noted). Host: 1× Tesla V100-32GB, CUDA 12.8, Torch 2.10+cu128.

| Profile | max_len | graphs | offload | decode tok/s | KV | Artifact |
|---|---:|---|---:|---:|---|---|
| Hybrid FP8E4M3 short smoke | 4096 | yes | 0 | ~46–48 e2e | — | `perf_qwen4_hybrid_fp8e4m3_1.6_20261214-155311.json` |
| Hybrid + eager + cpu-offload 4 | 131072 | no | 4 | **~2.6** | ~11.6 GiB / ~889k | `…_offload4_20261214-171737.json` |
| Hybrid graphs + util 0.95 (**best**) | 131072 | yes | 0 | **50.7–56.1** | **7.45 GiB / ~572k** | `…_graphs_128k_20261214-204308.json` |

**Guidance**

- Prefer **Qwen3.6 NVFP4 1.6** for Hermes long context (256k, lighter KV/token, higher decode).
- Prefer **Qwen4 Hybrid 128k** when you need Qwen4 / vision (`image:4`); ~50 tok/s is the practical 1× V100 row.
- Do not use eager+CPU-offload for interactive speed; keep CUDA graphs.

## Serve quick start

```bat
REM 1.5 live tree (unchanged):
scripts\windows\start-Qwen3.6-35B-A3B-NVFP4.cmd

REM 1.6 Qwen3.6 256k:
scripts\windows\start-Qwen3.6-35B-A3B-NVFP4-1.6.cmd

REM 1.6 Qwen4 Hybrid 128k (recommended):
scripts\windows\start-Qwen4-35B-Hybrid-FP8E4M3-1.6-128k.cmd
```

Hermes / Codex: base URL `http://127.0.0.1:8005/v1`, model id `qwen36-35b-nvfp4` or `qwen4-35b-hybrid-fp8`.

## Related docs

- [README.windows.md](https://github.com/Chugumoto/1Cat-vLLM-4Win/blob/v1.6.0.1w/README.windows.md) — download & serve
- [PERF_GATE.md](https://github.com/Chugumoto/1Cat-vLLM-4Win/blob/v1.6.0.1w/docs/windows/PERF_GATE.md) — Gate 5 Qwen4 Hybrid
- [v1.5.0.1w wheels](https://github.com/Chugumoto/1Cat-vLLM-4Win/releases/tag/v1.5.0.1w)
