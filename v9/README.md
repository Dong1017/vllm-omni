# Independent stage aborts: timeout and retry

A caller can time out while a thread still waits to enqueue an abort. Retrying at that point used to start a second abort for the same internal request ID. In the controlled queue test, **both callers still observed the intended outcomes** (first timed out, retry succeeded), but the transport delivered **two messages on v8 and one on v9**. The candidate keeps the original batch registered until its transport attempt settles.

This is an evidence-only update. Neither version is published code. The [manifest](manifest.json) pins source identities, environments and patch hashes. The [earlier archive](../README.md) covers a different comparison, upstream versus v2. Its 23-case result does not qualify v9.

## Results

| Observation | v8 with the v9 tests | v9 |
| --- | ---: | ---: |
| [Native package, CPU-marked pytest](pytest.json) | 37/38 passed, exit 1 | 38/38 passed, exit 0 |
| [Janus transport schedules](transport.json) | 16, no late parked ADD | 16, no late parked ADD |
| [Separate local full-queue retry](local.json) | 2 ABORT messages | 1 ABORT message |

Both native arms collected identical IDs. No skips or setup errors. Only `test_stage_abort_timeout_keeps_transport_owner` failed on the control. That test holds an abort callback open and checks ownership, not the number of messages a real worker executed. A single L20X was used to initialize the native platform. No model, HTTP server or distributed inference ran. The additional Janus schedules used controlled preparation and replies. Four caller cancellations propagated per arm.

The [local comparison](local.json) used selected frontend, engine and result-router methods, an executor thread, a one-slot queue and a controlled peer. Fill the slot, start a timed abort, retry after the first caller times out, then free capacity, count distinct queued RPCs and reply to each. The two messages on the control are not a claim of duplicate user-visible results. The separate overlap rows compare v2 to v9, not v8. Neither a pause return nor a 409 is evidence that a worker is idle. Deduplication is not claimed for all ordinary requests, nor across a completed transport failure and a new explicit retry.

**Submission remains blocked.** The [checks](checks.json) record the same Python 3.10 type error in the unmodified upstream and v9 at [the existing idle-control timeout](https://github.com/vllm-project/vllm-omni/blob/85cfe66c2827bf84fafb3ec887dbc5c4b3d4de75/vllm_omni/entrypoints/async_omni.py#L288). No hook was waived.

## Reproduction boundaries

Verify the public bytes from this directory with `sha256sum -c SHA256SUMS`. To rerun pytest, obtain the two source patches separately: the hashes identify them but this branch does not serve those Git objects. In clean, separate copies of the pinned upstream base, apply the v9 patch with `git apply --index` for the candidate. For the control, apply the v8 patch excluding the test file, then apply only the v9 test file. Check `git write-tree` against the manifest. The following commands show the control preparation and the equivalent test selection for either prepared tree. The original ran `pytest.main` in separate processes with additional origin and digest checks. The 24 selectors expand to 38 cases.

```sh
git apply --index --exclude=tests/entrypoints/test_async_omni.py "$PATCH_V8"
git apply --index --include=tests/entrypoints/test_async_omni.py "$PATCH_V9"
git write-tree
```

```sh
python -m pytest -q -p no:cacheprovider --tb=short -rs --run-level=core_model --junitxml=stage.xml \
  tests/entrypoints/test_async_omni.py::test_abort_settles_parked_stage_submit \
  tests/entrypoints/test_async_omni.py::test_run_entry_stage_yields_at_entry_stage \
  tests/entrypoints/test_async_omni.py::test_run_downstream_stage_resubmits_and_returns_finished_output \
  tests/entrypoints/test_async_omni.py::test_run_entry_stage_raises_error_response \
  tests/entrypoints/test_async_omni.py::test_abort_handles_internal_request_mapping \
  tests/entrypoints/test_async_omni.py::test_abort_keeps_request_states_until_generate_cleanup \
  tests/entrypoints/test_async_omni.py::test_abort_propagates_engine_errors_without_popping_state \
  tests/entrypoints/test_async_omni.py::test_generate_waits_for_abort_inside_cancelled_asgi_scope \
  tests/entrypoints/test_async_omni.py::test_generate_bounds_abort_inside_cancelled_asgi_scope \
  tests/entrypoints/test_async_omni_idle_sleep.py::test_default_disabled_preserves_manual_admission \
  tests/entrypoints/test_async_omni_idle_sleep.py::test_stage_request_rejected_when_idle_sleep_enabled \
  tests/entrypoints/test_async_omni_pause_sleep_routing.py::test_pause_abort_cancels_pending_submits \
  tests/entrypoints/test_async_omni_pause_sleep_routing.py::test_add_request_async_suspends_on_full_queue_without_wedging \
  tests/entrypoints/test_async_omni_pause_sleep_routing.py::test_abort_revokes_queue_parked_submit \
  tests/entrypoints/test_async_omni_pause_sleep_routing.py::test_revoked_submit_finishes_generate_as_abort \
  tests/entrypoints/test_async_omni_pause_sleep_routing.py::test_tracked_non_streaming_submit_runs_under_callers_slot \
  tests/entrypoints/test_async_omni_pause_sleep_routing.py::test_sleep_wait_survives_non_streaming_submit_scheduling_window \
  tests/entrypoints/test_async_omni_pause_sleep_routing.py::test_sleep_releases_pending_submit_admission \
  tests/entrypoints/test_async_omni.py::test_stage_abort_has_one_owner \
  tests/entrypoints/test_async_omni.py::test_failed_stage_abort_allows_retry \
  tests/entrypoints/test_async_omni.py::test_stage_abort_waiters_and_retry \
  tests/entrypoints/test_async_omni.py::test_overlapping_mixed_abort_shares_the_whole_batch \
  tests/entrypoints/test_async_omni.py::test_stage_abort_shutdown_is_not_an_ack \
  tests/entrypoints/test_async_omni.py::test_stage_abort_timeout_keeps_transport_owner
```

Only allowlisted projections of checked receipts are included. The local probe drivers, full logs and original XML remain separate. The checksums cover the distributed bytes, not the unshared inputs. This document and the tests were prepared with AI assistance using DeepSeek Harness and OpenAI's coding model.
