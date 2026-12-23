# MiniMax-H3 BF16 T2VA: one 4-NPU service per revision

Base `ef319fdeb84c8342cc77d489cd4f0c6de3b9d51d`. Candidate `cd65a07382d592710bf69bdce1f8c13d2c324494`. Single host, same four Ascend 910B2 devices. No profiling or overlap chunks enabled via CLI. Both servers use `MINDIE_SD_FA_TYPE=ascend_laser_attention`.

| Metric | Base first | Head first | Base hot p50 | Head hot p50 | Base hot max | Head hot max |
|---|---:|---:|---:|---:|---:|---:|
| `e2e_ms` | 410503.385 | 402253.782 | 211703.820 | 207097.530 | 212446.230 | 207172.687 |
| `stage_0_gen_ms` | 410274.188 | 401268.258 | 211513.489 | 206346.495 | 211722.136 | 206406.542 |
| `queue_wait_ms` | 0.661 | 0.656 | 0.852 | 0.742 | 1.021 | 1.345 |
| `outside_stage_0_ms` | 229.197 | 985.524 | 190.331 | 756.744 | 724.094 | 766.145 |
| `peak_alloc_mib` | 52512.883 | 51779.810 | 52512.883 | 52208.075 | 52512.883 | 52208.075 |
| `peak_reserved_mib` | 52852.000 | 52492.000 | 52854.000 | 52494.000 | 52854.000 | 52494.000 |
| `max_rank_host__encode_text_hidden_ms` | 3016.834 | 2811.446 | 994.278 | 987.752 | 1006.888 | 990.010 |
| `max_rank_host_diffuse_ms` | 294937.527 | 287659.415 | 204821.728 | 199706.491 | 204835.127 | 199713.080 |
| `max_rank_host_audio_until_video_ms` | 105350.747 | 104069.254 | 962.654 | 961.837 | 967.370 | 962.969 |
| `max_rank_host__decode_video_to_mp4_ms` | 4933.291 | 4947.409 | 4490.687 | 4489.468 | 4491.757 | 4491.463 |

The first request is not in the warm distribution. Warm p50 and max use the next three requests. Timed boundary: synchronous HTTP POST through receipt of the complete MP4. Host windows are maxima across ranks, not kernel times, and must not be summed. `outside_stage_0_ms` is the arithmetic residual, not an isolated encoder measurement. A worker extension captures data after the response and counts the optimized leaf; it does not override computation.

Both MP4 files are generated output, not ground truth. The first files are supplied for each arm. Other files are byte-identical; the measurements map every request to its SHA-256. Verified full RGB decode, stereo PCM and timelines at 1344x768, 124 frames, 24 fps. No accuracy claim for other prompts, devices, workloads or schedules.
