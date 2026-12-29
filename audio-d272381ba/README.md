# MiniMax-H3 audio component replay at d272381ba

Four fresh processes in off1 / on1 / on2 / off2 order on one 910B2, CANN 9.3.0.P253. All exited 0. `off` uses false and `on` omits the flag. A trusted FL2VA checkpoint, fixed real 50-step latent and actual audio VAE constructor (pipeline eligibility passed explicitly). Single input; no service benchmark. Each record: load_ms, six [host, wait, total] times in ms, hot median of the last five, peak allocated MiB, plus dispatch counted on a seventh untimed decode. Each WAV is the first output of its own process. Float32 WAV is interleaved stereo at 32 kHz; the recorded waveform SHA-256 is computed before packaging on planar FP32 bytes [1,2,165600]. No lossy conversion. PIDs and physical card IDs removed.

Use a clean copy of this directory, the matching checkout on PYTHONPATH and a single allocated B2. Set FL2VA to the trusted local partition (executes its model code). Replay adapts paths only. Checkpoint hashes and source identity are in plan.json.

```sh
sha256sum -c SHA256SUMS
for arm in off1 on1 on2 off2; do
  mkdir -p "$PWD/$arm/cache"
  HOME="$PWD/$arm" XDG_CACHE_HOME="$PWD/$arm/cache" ASCEND_CACHE_PATH="$PWD/$arm/cache" python replay.py "$arm" || exit 1
done
cmp off1.f32 on1.f32 && cmp off2.f32 on2.f32
```
