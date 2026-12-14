@echo off
REM Interactive OpenAI-compatible server:
REM   JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid-FP8E4M3 on 1x V100 (1.6 Windows).
REM Same stack as E:\src\start-qwen4-hybrid-fp8e4m3-smoke.cmd (graphs + 128k):
REM   util 0.95, no cpu-offload, no enforce-eager, DUAL_COMPILE=0, PLE disk/CPU.
REM Measured ~50–56 decode tok/s, KV ~7.45 GiB / ~572k tok.
REM Client model id: qwen4-35b-hybrid-fp8
REM Start from %%TEMP%% so Windows can load vllm\_C.pyd (repo cwd can lock the DLL).
REM Port 8005 (same as Qwen3.6 — only one model serve at a time on 1x V100).

cd /d %TEMP%
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set CUDA_VISIBLE_DEVICES=0
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "CUDA_HOME=%CUDA_PATH%"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set HF_HUB_DISABLE_XET=1
set VLLM_SM70_GDN_DECODE_FLASHQLA=0
rem No MTP draft scales in this Hybrid convert.
set VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS=0
rem Avoid dual-compile FULL warmup Shape 4097 vs (1,32).
set VLLM_SM70_QWEN38_DUAL_COMPILE=0
rem PLE table off GPU (disk/CPU worker), no hybrid device/host shards.
set VLLM_PLE_DISK_OFFLOAD=1
set VLLM_PLE_CPU_OFFLOAD=1
set VLLM_SM70_QWEN38_HYBRID_PLE=0
set VLLM_QWEN4EXP_PLE_HOST_GIB=0
set VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0

E:\venvs\1cat-win-1.6\Scripts\python.exe -m vllm.entrypoints.cli.main serve ^
  E:\hf-cache\hub\models--JMNI-Labs--Qwen4-35B-A3B-NVFP4-Hybrid-FP8E4M3\manual ^
  --served-model-name qwen4-35b-hybrid-fp8 ^
  --host 127.0.0.1 --port 8005 ^
  --dtype float16 --kv-cache-dtype fp8_e4m3 ^
  --max-model-len 131072 ^
  --max-num-batched-tokens 4096 ^
  --gpu-memory-utilization 0.95 ^
  --max-num-seqs 1 ^
  --attention-backend FLASH_ATTN_V100 ^
  --gdn-prefill-backend triton ^
  --trust-remote-code ^
  --disable-studio ^
  --limit-mm-per-prompt "{\"image\":4,\"video\":0}"

pause
