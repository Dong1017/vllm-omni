# Independent stage aborts: final source check

**v10 is a local candidate, not a published implementation.** The only difference from [v9](../v9/README.md) is the removal of four comment lines from the frontend. The test and documentation files are byte-identical. The [manifest](manifest.json) records both trees, patch digests and the exact line numbers removed. Neither source patch is distributed here.

| Check | Result | Scope |
| --- | --- | --- |
| [Native pytest](../v9/pytest.json) | 37/38 to 38/38 | v8 with the new tests versus v9 only. Not rerun on v10. |
| Source comparison | Same AST, 126 code objects matched excluding source positions | Local Python 3.12.16. Traceback line numbers can differ. |
| [Full-queue retry](observations.json) | One ABORT delivered on v10 after the first caller timed out | Selected engine methods, a real executor thread, one queue slot and a controlled peer. |
| [Local transport schedules](observations.json) | 16 matched v9; no late parked ADD | Selected frontend methods and Janus 2.0.0, not a service test. |
| Default type check | Python 3.10 failed on upstream and v10 | Same existing idle-control line. No suppression was added. |
| Manual type check | Python 3.11 passed on upstream and v10 | Supplemental only. The default gate remains red. |

An individual waiter may time out while its transport is still blocked. Sharing that attempt prevents the tested duplicate submission; it does not bound the queue put, prove service-wide quiescence or guarantee global deduplication across unrelated ordinary requests. No HTTP request, model inference or performance claim is covered.

## Verification

From this directory, run `sha256sum -c SHA256SUMS`. With the separately obtained patches, apply each to a clean copy of the upstream commit, verify `git write-tree`, then compare the module bytes after omitting only lines 1014, 1015, 1017 and 1063 in v9. The local comparison checked syntax, nested code instructions, exception tables, names, argument layouts and constants. The private harness also reran five groups of source-method checks. These are distinct from the [native test selection](../v9/README.md#reproduction-boundaries).

For the same three paths on each of the unmodified upstream and v10 trees, use the repository's configured hook environments:

```sh
pre-commit run --verbose --show-diff-on-failure --files \
  docs/features/independent_stage_execution.md tests/entrypoints/test_async_omni.py vllm_omni/entrypoints/async_omni.py
pre-commit run mypy-3.11 --hook-stage manual --verbose --show-diff-on-failure --files \
  docs/features/independent_stage_execution.md tests/entrypoints/test_async_omni.py vllm_omni/entrypoints/async_omni.py
```

The [default configuration](https://github.com/vllm-project/vllm-omni/blob/85cfe66c2827bf84fafb3ec887dbc5c4b3d4de75/.pre-commit-config.yaml#L91-L112) and the [existing timeout](https://github.com/vllm-project/vllm-omni/blob/85cfe66c2827bf84fafb3ec887dbc5c4b3d4de75/vllm_omni/entrypoints/async_omni.py#L288) were not changed. This archive contains sanitized observations, not the private execution logs or drivers. AI assistance: DeepSeek Harness with OpenAI's coding model assisted with code, tests and validation notes.
