# Benchmark Evidence for vllm-project/vllm-omni#11977

## Environment

- **Code revision**: upstream `main` HEAD `075a4ba3e` (2026-12-11)
- **vLLM**: 0.35.0
- **Hardware**: 4x H200 (single lease, all 6 arms sequential)
- **Workload**: MiniMax-H3 `t2va`, `1344x768`, `audio_flow_shift=3.0`, concurrency 1, 1 warmup + 3 measured runs per arm
  - 50-step arms: `duration=5.0`, `seed=1101` (`perf_t2va.jsonl` prompt)
  - 8-step arms: `num_frames=209`, `fps=24`

## Summary of Per-Arm Timings

| Arm | Warmup (s) | Measured Runs (s) | Mean (s) | Output Size (bytes) |
| --- | ---: | --- | ---: | ---: |
| `hsdppartial_mainhead_50step` (before) | 89.1511 | 75.7634, 75.4530, 75.4944 | 75.5703 | 3,507,534 |
| `nohsdp_mainhead_offload2048_50step` (after) | 126.8323 | 73.9016, 73.6419, 73.6678 | 73.7371 | 3,507,534 |
| `hsdpfull_mainhead_8step` | 47.2979 | 29.7767, 29.6241, 29.6035 | 29.6681 | 3,281,204 |
| `hsdpfull_mainhead_8step_repeat` | 44.1637 | 29.6391, 29.6786, 29.6283 | 29.6487 | 3,281,204 |
| `hsdppartial_mainhead_8step` | 43.0421 | 29.2648, 29.2177, 29.3363 | 29.2729 | 6,288,539 |
| `nohsdp_mainhead_offload2048_8step` | 59.0304 | 29.0900, 28.9960, 29.0273 | 29.0378 | 3,281,204 |

## Playable 50-Step Outputs (Before vs After)

Both MP4 files are byte-for-byte identical (video PSNR `inf`, SSIM `1.000000`, audio `max_abs=0.0`):

- Before (partial HSDP, 18 of 50 blocks): `outputs/hsdppartial_mainhead_50step_run1.mp4`
  - Size: `3507534` bytes
  - SHA256: `4d0120858886db95be08a29be35bcf39b391d1eb6f72aff160d16ff4b0d1730f`
- After (no HSDP, adaLN offload, 2048 MiB cache): `outputs/nohsdp_mainhead_offload2048_50step_run1.mp4`
  - Size: `3507534` bytes
  - SHA256: `4d0120858886db95be08a29be35bcf39b391d1eb6f72aff160d16ff4b0d1730f`

## Files

- `parity.json` — 9 parity pairs (per-arm determinism + before-vs-after)
- `results/*.json` — raw per-run benchmark JSON records for all 6 arms
- `outputs/*.mp4` — playable before/after 50-step MP4 outputs
