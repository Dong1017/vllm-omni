# MiniMax-H3 BF16 T2VA: one 4-NPU service per revision

Base `ef319fdeb84c8342cc77d489cd4f0c6de3b9d51d`. Candidate `c921e151970497e5453d2e00892b27ac2b35d5ea`. Single host, same four Ascend 910B2 devices. No profiling or overlap chunks enabled via CLI. Both servers use `MINDIE_SD_FA_TYPE=ascend_laser_attention`.

| Metric | Base first | Head first | Base hot p50 | Head hot p50 | Base hot max | Head hot max |
|---|---:|---:|---:|---:|---:|---:|
| `e2e_ms` | 410503.385 | 450836.137 | 211703.820 | 207010.521 | 212446.230 | 207057.048 |
| `stage_0_gen_ms` | 410274.188 | 449887.342 | 211513.489 | 206534.811 | 211722.136 | 206561.795 |
| `queue_wait_ms` | 0.661 | 0.649 | 0.852 | 0.608 | 1.021 | 0.705 |
| `outside_stage_0_ms` | 229.197 | 948.794 | 190.331 | 513.253 | 724.094 | 522.237 |
| `peak_alloc_mib` | 52512.883 | 51779.810 | 52512.883 | 52208.075 | 52512.883 | 52208.075 |
| `peak_reserved_mib` | 52852.000 | 52492.000 | 52854.000 | 52494.000 | 52854.000 | 52494.000 |
| `max_rank_host__encode_text_hidden_ms` | 3016.834 | 3437.923 | 994.278 | 1235.419 | 1006.888 | 1256.538 |
| `max_rank_host_diffuse_ms` | 294937.527 | 336750.155 | 204821.728 | 199678.740 | 204835.127 | 199734.536 |
| `max_rank_host_audio_until_video_ms` | 105350.747 | 102721.372 | 962.654 | 960.291 | 967.370 | 960.856 |
| `max_rank_host__decode_video_to_mp4_ms` | 4933.291 | 4990.479 | 4490.687 | 4487.508 | 4491.757 | 4489.229 |

The first request is not in the warm distribution. Warm p50 and max use the next three requests. Timed boundary: synchronous HTTP POST through receipt of the complete MP4. Host windows are maxima across ranks, not kernel times, and must not be summed. `outside_stage_0_ms` is the arithmetic residual, not an isolated encoder measurement. A worker extension captures data after the response and counts the optimized leaf; it does not override computation.

Both MP4 files are generated output, not ground truth. The first files are supplied for each arm. Other files are byte-identical; the measurements map every request to its SHA-256. Verified full RGB decode, stereo PCM and timelines at 1344x768, 124 frames, 24 fps. No accuracy claim for other prompts, devices, workloads or schedules.
