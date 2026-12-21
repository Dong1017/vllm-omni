# Reproduction and evidence boundaries

## Inputs

The [manifest](manifest.json) records the upstream commit, local test-only control tree, local candidate tree, patch digest and individual file identities. The control adds only the candidate test file to the original code. The candidate additionally changes the entrypoint and documentation. The documentation was not loaded during pytest. Do not use this evidence branch as a source checkout.

The full code patch is deliberately separate. To repeat the test, obtain the corresponding candidate diff from the author or a subsequent code submission. In two clean, disposable source copies at the pinned upstream commit, apply the full patch to one and only its test hunk to the other. Verify the patch SHA-256, then check the resulting trees with `git write-tree` in those disposable copies. The commands below do not download or select a later patch.

```sh
# Control copy only
git apply --index --include=tests/entrypoints/test_async_omni.py "$PATCH"
git write-tree
```

```sh
# Candidate copy only
git apply --index "$PATCH"
git write-tree
```

## Test selection

The original run used `pytest.main` twice, in separate Python processes with an origin-checking plugin. It checked collected test paths, unwrapped method sources, case identities, source-file digests and the loaded runtime before accepting the results. The following equivalent test selection omits that private plugin. Run in each prepared source copy with a compatible vLLM-Omni test environment. The 18 selectors expand to 23 cases. The control is expected to exit 1; the candidate exited 0.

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
  tests/entrypoints/test_async_omni_pause_sleep_routing.py::test_sleep_releases_pending_submit_admission
```

The regression fills a one-slot queue, starts either stage submission, waits for that put to start, then calls targeted abort or pause-abort before allowing the put to progress. The original four cases failed because the expected revocation error was not raised. The candidate verifies the 409 exception, exactly one abort for the internal ID, no late insertion and empty request and pending-submit tables.

## Independent transport and lifecycle checks

The native transport probe is additional to pytest. For each stage route and cancellation source, hold either a one-slot Janus put or the owner notification after insertion. In a separate owner loop run the package submission bridge. Use the correlated abort client with a controlled peer; for targeted abort let the peer take the slot and acknowledge the abort before resuming an unrevoked put. Keep the ordinary and caller-cancel controls. `late` counts only explicit and pause aborts in the parked case. A landed case has one insertion by construction. `settled_at_abort` refers to the owner put, not completion on the device.

The parked probe does not establish a barrier at pause return. Owner capacity in the controlled abort case was released at delegation. The [additional overlap probe](experiments/overlap.json) ran locally on Python 3.12.16, Janus 2.0.0 and AnyIO 4.14.2, not the native comparison environment. Hold the owner notification after ADD insertion, cancel the targeted abort while the submit is unwinding, then release cleanup and retry. Separately, hold a pause-triggered abort callback, start a targeted abort for the same external ID, then allow both to finish. Count nonempty delegated ID batches. The reference is one uninterrupted targeted abort.

The other CPU traces under `experiments/` use selected source methods, a controlled CPU worker and the separate worker tree identified in the manifest. For retirement, block the running request, optionally queue a peer, acknowledge via the stage pool and compare immediate switching, pending metrics, timeout and a full drain. For delivery, hold the first result in postprocessing or after the frontend has taken it, optionally enqueue another request, then compare the order of the first write and receipt of A. For cancellation, keep the old output at the frontend and cancel its caller before or during the wait. Compare an untyped task completion signal with explicit delivery status. The private drivers and combined worker tree are not distributed, so the archive supports checking the recorded outcomes but not standalone reruns of these extra experiments.

## Lint

The following file-scoped command was run in isolated copies of the unmodified base and the candidate, not the test-only control. Both exited 1. The shared failing diagnostic is in [checks.json](checks.json).

```sh
pre-commit run --verbose --show-diff-on-failure --files \
  docs/features/independent_stage_execution.md \
  tests/entrypoints/test_async_omni.py \
  vllm_omni/entrypoints/async_omni.py
```
