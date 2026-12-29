# MiniMax-H3 audio decoder — default vs disabled

Candidate `533af23292214ad7699e0d771f2598ace2bd55ca`. B1: one disabled/default pair on this revision, with both first-call waveforms saved. B2: two pairs on `0c9453c249fe148ada541ca59bce3a7b36482fe4` (identical production tree, subsequent commit adds constructor tests only); hashes, not audio files, retained from B2. All measured runs exited 0. Separate B2 artifact capture timed out and is excluded from timings. No HTTP measurement. Versions in each record; CANN 9.3.0.P253.

`off` means explicit false, `on` means no flag. Times in ms: [host, post-return wait, total] for one first and five warm decodes. `hot` is the median of the latter five. The seventh untimed decode checks dispatch. Peak allocated memory is in MiB. One input from a 50-step, 124-frame generation, packed FP32 rows [414,32]. WAV files are interleaved IEEE FP32 stereo at 32 kHz; waveform hashes are of contiguous planar [1,2,165600] FP32 bytes before WAV packaging. No cross-model claim.

Use an isolated copy of this directory, vLLM-Omni at the candidate revision on PYTHONPATH and one allocated B1/B2 device. Point FL2VA at a trusted local MiniMax-H3 FL2VA partition (runs checkpoint code). Replay script adapts paths/device checks for portability. Use a clean work directory per replay; for B2 give each process separate cache directories as well.

```sh
sha256sum -c SHA256SUMS
for arm in off1 on1; do python replay.py "$arm" || exit 1; done
cmp off1.f32 on1.f32
```
