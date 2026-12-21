# Independent stage aborts: paired evidence

**Scope:** two independent stage calls in vLLM-Omni, not a service-wide drain. When a submission is parked on a full queue, the original implementation can enqueue it after the abort call returns. The tested candidate tracks the submission and reports its revocation to the caller as `OmniClientError(409)`. A request already placed on the owner loop still needs an abort. Neither a 409 nor an empty request table proves the worker stopped.

This branch contains only evidence, not the source change, a PR, or a release. The [manifest](manifest.json) identifies the exact tested trees, changed files and patch digest. The upstream base is [85cfe66c](https://github.com/vllm-project/vllm-omni/commit/85cfe66c2827bf84fafb3ec887dbc5c4b3d4de75). The candidate is a **local staged tree**, not a published commit. Test-only control and candidate used identical regression test bytes. Tree IDs identify the inputs; this archive does not make unpublished Git objects fetchable.

## Open correctness issue

**The candidate is not ready for a code PR.** The original tests cover one cancellation source at a time. A [separate local overlap probe](experiments/overlap.json) recorded a different outcome when the ADD had landed and the owner notification was delayed. On both routes, a normal targeted abort delegated one nonempty ID batch, cancellation of that abort during settlement delegated zero, and pause-abort overlapped by targeted abort delegated two. In each case the stage returned 409 and a retry by external ID found no remaining ID. This measures frontend delegation to a controlled callback, not worker execution. It does not show a duplicate user-visible result. A single owner must finish bounded cleanup even when its caller is cancelled.

## What was observed

| Check | Original code with regression tests | Candidate |
| --- | ---: | ---: |
| [Native CPU-marked pytest, identical case IDs](native/pytest.json) | 19/23 passed | 23/23 passed |
| [Late insertions under the four controlled parked schedules](native/transport.json) | 4/4 | 0/4 |
| [Caller cancellations propagated](native/transport.json) | 4/4 | 4/4 |

The control failed only the four new cases: entry or downstream, targeted abort or pause-abort. No pytest case skipped or errored. The full package was imported using one L20X for platform initialization. No model, HTTP server or distributed inference was run. The additional 16 scenarios per arm used Janus and the correlated RPC router with synthetic request preparation and abort acknowledgements. The probe deliberately delayed the owner notification or withheld queue capacity; it is not a frequency estimate. In the already-inserted scenarios the old submission was not erased from history.

**Not submission-ready:** [pre-commit checks](checks.json) compared the unmodified upstream tree (not the test-only control) with the candidate. Each passed 20 hooks and failed one. Both fail the [existing idle-switch line](https://github.com/vllm-project/vllm-omni/blob/85cfe66c2827bf84fafb3ec887dbc5c4b3d4de75/vllm_omni/entrypoints/async_omni.py#L288) under the configured Python 3.10 type check. Eight hooks had no matching files. No check was waived. Runtime tests do not override that failure.

## Separate CPU experiments, not product guarantees

- [Dispatch retirement](experiments/retirement.json): in ten forced schedules the abort acknowledgement preceded completion of work on A. Four complete drains switched to B; six negative controls did not write. Four queued peers never ran. Metric-only outputs passed through the normal consumer.
- [Default dispatcher](experiments/handoff.json): in three controlled windows the engine-only comparator installed B before delivery of A. Waiting for delivery preserved order in all three. Six timeouts or controller cancellations made no write.
- [Caller cancellation](experiments/cancellation.json): treating a completed call as successful delivery allowed six premature writes in a private comparator. The wait-only experiment made none. Delayed old outputs were not delivered to a replacement request.

The CPU experiments use selected source methods and a controlled worker. They are **not** the native package comparison above, a claim of production traffic corruption, or a shipped switch. No H6 implementation is distributed here.

## Audit and reproduction

Run `sha256sum -c SHA256SUMS` from this branch root. See [reproduction notes](REPRODUCE.md) for commands, inputs and missing prerequisites. The JSON records are projections of checked receipts; raw machine logs, host paths, process IDs, full module inventories and private drivers are not distributed. Checksums cover the distributed bytes. They do not certify unshared inputs.

AI assistance: DeepSeek Harness with OpenAI's coding model assisted with the staged change, tests, verification and this evidence summary.
