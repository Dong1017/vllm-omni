# MiniMax-H3 BF16 T2VA: one 4-NPU service per revision

Base `ef319fdeb84c8342cc77d489cd4f0c6de3b9d51d`. Candidate `839466d353b1921c2b1712b6b06cbb5485556348`. Single host, same four Ascend 910B2 devices. No profiling or overlap chunks enabled via CLI. Both servers use `MINDIE_SD_FA_TYPE=ascend_laser_attention`.

| Metric | Base first | Head first | Base hot p50 | Head hot p50 | Base hot max | Head hot max |
|---|---:|---:|---:|---:|---:|---:|
| `e2e_ms` | 410503.385 | 419114.919 | 211703.820 | 212186.691 | 212446.230 | 212552.755 |
| `stage_0_gen_ms` | 410274.188 | 418954.458 | 211513.489 | 211773.720 | 211722.136 | 211910.637 |
| `queue_wait_ms` | 0.661 | 0.624 | 0.852 | 8.539 | 1.021 | 11.690 |
| `outside_stage_0_ms` | 229.197 | 160.462 | 190.331 | 412.970 | 724.094 | 902.490 |
| `peak_alloc_mib` | 52512.883 | 52512.883 | 52512.883 | 52512.883 | 52512.883 | 52512.883 |
| `peak_reserved_mib` | 52852.000 | 52852.000 | 52854.000 | 52854.000 | 52854.000 | 52854.000 |
| `max_rank_host__encode_text_hidden_ms` | 3016.834 | 3415.508 | 994.278 | 1246.104 | 1006.888 | 1276.758 |
| `max_rank_host_diffuse_ms` | 294937.527 | 343879.569 | 204821.728 | 204810.470 | 204835.127 | 204839.171 |
| `max_rank_host_audio_until_video_ms` | 105350.747 | 64933.479 | 962.654 | 975.191 | 967.370 | 981.784 |
| `max_rank_host__decode_video_to_mp4_ms` | 4933.291 | 4960.008 | 4490.687 | 4485.878 | 4491.757 | 4489.175 |

The first request is not in the warm distribution. Warm p50 and max use the next three requests. Timed boundary: synchronous HTTP POST through receipt of the complete MP4. Host windows are maxima across ranks, not kernel times, and must not be summed. `outside_stage_0_ms` is the arithmetic residual, not an isolated encoder measurement. A worker extension captures data after the response and counts the optimized leaf; it does not override computation.

Both MP4 files are generated output, not ground truth. The first files are supplied for each arm. Other files are byte-identical; the measurements map every request to its SHA-256. Verified full RGB decode, stereo PCM and timelines at 1344x768, 124 frames, 24 fps. No accuracy claim for other prompts, devices, workloads or schedules.

Additional same-head control with `minimax_h3_audio_vae_fast_ops=false` ran after the default head: first HTTP 412350.254 ms vs 419114.919 ms enabled. Maximum-rank host audio-to-video interval 105916.168 ms vs 64933.479 ms enabled. Denoise interval 296170.872 ms vs 343879.569 ms enabled. This is not evidence of a net first-request speedup. See the head-off records for all four requests.
