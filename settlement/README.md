# Terminal output ownership and in-process dispatch

These are two independent fixes. A terminal response can be reported before the stream releases its queue. Separately, after a fatal worker failure, a callback alone cannot stop RPCs or requests already queued on the engine. No admission protocol, hot swap, or device failure detection was added by the experiment.

## Reproduce the module tests

The [manifest](manifest.json) lists the two signed commits, their respective merge bases, and the source blobs. From a clean checkout of each merge base, apply only that change's test delta, then repeat at its full signed commit. Use the same environment and run the corresponding module:

```bash
python -m pytest -q -p no:cacheprovider --tb=short -rs --run-level=core_model tests/diffusion/test_diffusion_engine_cleanup.py
python -m pytest -q -p no:cacheprovider --tb=short -rs --run-level=core_model tests/diffusion/test_uniproc_executor.py
```

The tests are CPU-marked. Each comparison used identical case IDs. The terminal control passed 55/59, failing all four new cases at the queue-ownership assertion; the signed commit passed 59/59. The dispatch control passed 23/24: synchronization still reached the failed worker. The signed commit passed 24/24. The [test receipts](tests.json) include the process exit codes, expected failures, case IDs and JUnit digests. Neither a healthy GPU nor mocked worker results prove actual device failure handling.

## Isolated CPU cross-check

The [16 observations](schedules.json) are a separate source-body experiment. Start the request scheduler with one slot and the in-process executor. Block the first fixture call, queue a ping (P) and the next request (N) in both orders, then release the first call to raise. Force the health probe to return usable or unusable. At the error handler, check whether the original queue is still registered; count actual worker calls rather than future completion. Check both streams again at shutdown. The fixture supplied the worker, health result, success formatter and engine-dead exception type. This is not an end-to-end serving run.

| Source | Old queue still registered at error (of 4) | Worker calls after fatal result (of 4) | Rejected next stream still registered | Successful recoverable schedules |
| --- | ---: | ---: | ---: | ---: |
| Main | 4 | 4 | Not rejected | 2/2 |
| Terminal only | 0 | 4 | Not rejected | 2/2 |
| Dispatch only | 4 | 0 | 2/2 | 2/2 |
| Both | 0 | 0 | 0/2 | 2/2 |

All queues eventually retired, including on main. The distinction is the time of error delivery, not a permanent leak. The two changes applied in either order produce the same integrated tree. These observations do not establish a global drain, safe recovery on a healthy device, or a performance result. Raw logs, private drivers and site identifiers are omitted. AI assistance: DeepSeek Harness with OpenAI’s coding model helped prepare the checks and summarize the observations.
