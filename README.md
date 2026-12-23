# MiniMax-H3 BF16 T2VA: 4 × Ascend 910B2

All media are **model-generated outputs** of MiniMaxAI/MiniMax-H3 from the public H3 performance prompt, not ground truth. See each measurements file for the revision, model digest, exact input and serving settings. Concurrency 1, 50 steps, 1344×768, 124 frames at 24 fps, stereo 32 kHz. One first response and three repeats per server. The two comparisons share a base run. The additional audio control is the same code with the optimization explicitly disabled.

- [Attention measurements](attention/measurements.json) · [results](attention/results.md) · [base MP4](attention/base.mp4) · [head MP4](attention/head.mp4) · [decoded comparison](attention/quality.json)
- [Audio measurements](audio/measurements.json) · [results](audio/results.md) · [base MP4](audio/base.mp4) · [head MP4](audio/head.mp4) · [head disabled MP4](audio/head-off.mp4) · [decoded comparison](audio/quality.json)

Only the first returned MP4 for each arm is stored; all repeat responses have the same SHA-256 and file length. Each run was compared with the same fixed reference. The files and all decoded RGB and PCM values agree, including frame and sample timelines. The first response is excluded from warm statistics. The benchmark uses the synchronous public HTTP endpoint and collects rank-side observations with a validation worker extension. These are single-device-group observations, not profiled nightly results or evidence for arbitrary inputs.

AI assistance: DeepSeek Harness with GPT-6.3 Astra prepared tests and measurement summaries.
