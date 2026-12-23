# MiniMax-H3 BF16 T2VA: one 4-NPU service per revision

Base `ef319fdeb84c8342cc77d489cd4f0c6de3b9d51d`. Candidate `a66ef1d13bf4344b6d4a69fa67f01937621be580`. Single host, same four Ascend 910B2 devices. No profiling or overlap chunks enabled via CLI. Both servers use `MINDIE_SD_FA_TYPE=ascend_laser_attention`.

| Metric | Base first | Head first | Base hot p50 | Head hot p50 | Base hot max | Head hot max |
|---|---:|---:|---:|---:|---:|---:|
| `e2e_ms` | 410503.385 | 416428.563 | 211703.820 | 207021.035 | 212446.230 | 207224.279 |
| `stage_0_gen_ms` | 410274.188 | 415458.353 | 211513.489 | 206497.784 | 211722.136 | 206499.571 |
| `queue_wait_ms` | 0.661 | 0.622 | 0.852 | 0.627 | 1.021 | 0.643 |
| `outside_stage_0_ms` | 229.197 | 970.210 | 190.331 | 523.251 | 724.094 | 724.707 |
| `peak_alloc_mib` | 52512.883 | 51779.810 | 52512.883 | 52208.075 | 52512.883 | 52208.075 |
| `peak_reserved_mib` | 52852.000 | 52492.000 | 52854.000 | 52494.000 | 52854.000 | 52494.000 |
| `max_rank_host__encode_text_hidden_ms` | 3016.834 | 3028.659 | 994.278 | 842.178 | 1006.888 | 957.106 |
| `max_rank_host_diffuse_ms` | 294937.527 | 290409.752 | 204821.728 | 199742.023 | 204835.127 | 199813.553 |
| `max_rank_host_audio_until_video_ms` | 105350.747 | 115094.025 | 962.654 | 964.437 | 967.370 | 969.872 |
| `max_rank_host__decode_video_to_mp4_ms` | 4933.291 | 4978.897 | 4490.687 | 4486.739 | 4491.757 | 4498.000 |

The first request is not in the warm distribution. Warm p50 and max use the next three requests. Timed boundary: synchronous HTTP POST through receipt of the complete MP4. Host windows are maxima across ranks, not kernel times, and must not be summed. `outside_stage_0_ms` is the arithmetic residual, not an isolated encoder measurement. A worker extension captures data after the response and counts the optimized leaf; it does not override computation.

Both MP4 files are generated output, not ground truth. The first files are supplied for each arm. Other files are byte-identical; the measurements map every request to its SHA-256. Verified full RGB decode, stereo PCM and timelines at 1344x768, 124 frames, 24 fps. No accuracy claim for other prompts, devices, workloads or schedules.
