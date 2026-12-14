# Benchmark Evidence for vllm-project/vllm-omni#11977

## 1. GPU Measurements (4x H200, upstream `main` HEAD `075a4ba3e`)

- **Code revision**: upstream `main` HEAD `075a4ba3e` (2026-12-11)
- **vLLM**: 0.35.0
- **Hardware**: 4x H200 (single lease, all 6 arms sequential; uncalibrated on H100/B200)
- **Workload**: MiniMax-H3 `t2va`, `1344x768`, `audio_flow_shift=3.0`, concurrency 1, 1 warmup + 3 measured runs per arm
  - 50-step arms: `duration=5.0`, `seed=1101` (`perf_t2va.jsonl` prompt)
  - 8-step arms: `num_frames=209`, `fps=24`

### Summary of Per-Arm GPU Timings

| Arm | Warmup (s) | Measured Runs (s) | Mean (s) | Output Size (bytes) |
| --- | ---: | --- | ---: | ---: |
| `hsdppartial_mainhead_50step` (before) | 89.1511 | 75.7634, 75.4530, 75.4944 | 75.5703 | 3,507,534 |
| `nohsdp_mainhead_offload2048_50step` (after) | 126.8323 | 73.9016, 73.6419, 73.6678 | 73.7371 | 3,507,534 |
| `hsdpfull_mainhead_8step` | 47.2979 | 29.7767, 29.6241, 29.6035 | 29.6681 | 3,281,204 |
| `hsdpfull_mainhead_8step_repeat` | 44.1637 | 29.6391, 29.6786, 29.6283 | 29.6487 | 3,281,204 |
| `hsdppartial_mainhead_8step` | 43.0421 | 29.2648, 29.2177, 29.3363 | 29.2729 | 6,288,539 |
| `nohsdp_mainhead_offload2048_8step` | 59.0304 | 29.0900, 28.9960, 29.0273 | 29.0378 | 3,281,204 |

### Playable 50-Step GPU Outputs (Before vs After)

Both MP4 files are byte-for-byte identical (video PSNR `inf`, SSIM `1.000000`, audio `max_abs=0.0`):

- Before (partial HSDP, 18 of 50 blocks): `outputs/hsdppartial_mainhead_50step_run1.mp4`
  - Size: `3507534` bytes, SHA256: `4d0120858886db95be08a29be35bcf39b391d1eb6f72aff160d16ff4b0d1730f`
- After (no HSDP, adaLN offload, 2048 MiB cache): `outputs/nohsdp_mainhead_offload2048_50step_run1.mp4`
  - Size: `3507534` bytes, SHA256: `4d0120858886db95be08a29be35bcf39b391d1eb6f72aff160d16ff4b0d1730f`

---

## 2. NPU Measurements (4x Ascend 910B1, uncalibrated on A3)

- **Hardware**: 4x Ascend 910B1 (`MINDIE_SD_FA_TYPE=ascend_laser_attention`, `--diffusion-attention-backend FLASH_ATTN`, DiT resident + `text_encoder` layer offload + `minimax_h3_adaln_offload=true`; not measured on Ascend A3)
- **vLLM**: 0.34.0 (pre-`main` tree)
- **Workload**: MiniMax-H3 `t2va`, `1344x768`, 50 steps, `duration=5.0`, `fps=24`, `flow_shift=12.0`, `audio_flow_shift=3.0`, `seed=1101`, `crf=25` / `preset=ultrafast`, concurrency 1, 1 warmup + 3 measured runs per arm
  - Output streams (`ffprobe`): video `h264` 1344x768 24 fps (124 frames), audio `aac` 32000 Hz stereo (163 frames)

### Session A: Same-tree 256 MiB vs 2048 MiB A/B (`npu/run_cache_ab_20261211_2108/`)

Both arms ran on the exact same tree (`ff276c73d` + `#11898` + `#11903` + `#11940`; `#11903` and `#11940` are SM90-only / audio-VAE) in a single 4-card lease on 2026-12-11, varying only `minimax_h3_adaln_cache_mb` (default 256 vs 2048):

| Arm | Warmup (s) | Measured Runs (s) | Mean (s) | Median (s) | Output Size (bytes) |
| --- | ---: | --- | ---: | ---: | ---: |
| `npu_stack_cache256` (before, default 256 MiB) | 449.303 | 286.116, 285.547, 285.508 | 285.724 | 285.547 | 1,316,602 |
| `npu_stack_cache2048` (after, 2048 MiB) | 448.653 | 215.104, 215.448, 214.649 | 215.067 | 215.104 | 1,316,602 |

- Delta: `-70.657 s` (`-24.73%`), non-overlapping run ranges.
- Output parity: byte-for-byte identical MP4 (video + audio streams identical; SHA256 `958fbdeef8b6018046cec701c6e33efa5a81dbec9849b53449358a5d2203c410`, PSNR `inf`, SSIM `1.000000`).

### Session B: Earlier baseline-tree (`01f5a2e29`, hard-coded 256 MiB) vs stack (`2048 MiB`) (`npu/run_vsgl_20261211_0932/`)

Ran in a single 4-card lease on 2026-12-11 (arms differed in code as well as budget):

| Arm | Warmup (s) | Measured Runs (s) | Mean (s) | Median (s) | Output Size (bytes) |
| --- | ---: | --- | ---: | ---: | ---: |
| `npu_base` (`01f5a2e29`, 256 MiB) | 451.881 | 267.660, 267.129, 267.344 | 267.378 | 267.344 | 1,316,602 |
| `npu_stack` (2048 MiB) | 469.668 | 214.633, 214.624, 214.815 | 214.691 | 214.633 | 1,316,602 |

- Delta: `-52.687 s` (`-19.71%`).
- Output parity: byte-for-byte identical MP4 to both arms of Session A (same SHA256 `958fbdeef8b6018046cec701c6e33efa5a81dbec9849b53449358a5d2203c410`, PSNR `inf`, SSIM `1.000000`).

### Playable 50-Step NPU Outputs (Before vs After)

- Session A before (256 MiB): `npu/run_cache_ab_20261211_2108/outputs/npu_stack_cache256_run1.mp4` (`1,316,602` bytes, SHA256 `958fbdeef8b6018046cec701c6e33efa5a81dbec9849b53449358a5d2203c410`)
- Session A after (2048 MiB): `npu/run_cache_ab_20261211_2108/outputs/npu_stack_cache2048_run1.mp4` (`1,316,602` bytes, SHA256 `958fbdeef8b6018046cec701c6e33efa5a81dbec9849b53449358a5d2203c410`)
- Session B before (`01f5a2e29`, 256 MiB): `npu/run_vsgl_20261211_0932/outputs/npu_base_run1.mp4` (`1,316,602` bytes, SHA256 `958fbdeef8b6018046cec701c6e33efa5a81dbec9849b53449358a5d2203c410`)
- Session B after (2048 MiB): `npu/run_vsgl_20261211_0932/outputs/npu_stack_run1.mp4` (`1,316,602` bytes, SHA256 `958fbdeef8b6018046cec701c6e33efa5a81dbec9849b53449358a5d2203c410`)

## Files

- `parity.json` — GPU 9-pair parity report
- `results/*.json` — raw per-run benchmark JSON records for all 6 GPU arms
- `outputs/*.mp4` — playable before/after 50-step GPU MP4 outputs
- `npu/npu_parity.json` — NPU SHA256 + PSNR/SSIM parity report
- `npu/run_cache_ab_20261211_2108/` — same-tree 910B1 256 vs 2048 MiB raw JSONs, client logs, and playable before/after MP4s
- `npu/run_vsgl_20261211_0932/` — earlier 910B1 base vs stack raw JSONs, client logs, and playable before/after MP4s
