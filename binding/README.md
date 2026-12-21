# Does restoring the output restore method lookup?

A naive control saved the original bound method, installed a replacement, and wrote the saved method back to the instance. The next output matched startup (7), but a later class-method change still returned 7 instead of 107. This is an intentionally incorrect comparator, not an assertion about a service on main. In the same check, explicit restoration by the signed helper and an untouched sibling both returned 107.

## Exact standalone head

The [manifest](manifest.json) records the commit, merge base, source blobs, environment and probe digest. The signed head has no graph changes. Run the following command in its checkout for the CPU-marked suite:

```bash
python -m pytest -q -p no:cacheprovider --tb=short -rs --run-level=core_model tests/diffusion/test_forward_binding.py
```

All 38 cases passed with no skips or errors. [Test receipt](tests.json). The separate CUDA probe below is not part of that pytest command. It ran on one NVIDIA L20X as reported by PyTorch, with no distributed group or checkpoint.

## Additional CUDA control

Use one eager module with a persistent 16-element float32 parameter of twos. Use `module(x)` throughout. A returns `x * weight + 1`, E is a distinct wrapper calling A, B returns `x * weight + 10`, and C raises a controlled error. Check pre/post hooks, an extra hit for E, unchanged inputs, unchanged weight and storage address, a sibling, and the absence of an instance override after restore. Reject a new alias between planning and applying. Selecting the same binding must not advance the revision.

The [ten cycles](observations.json) returned A(3)=7, E(3)=7, B(3)=16, B(5)=20, then the C error, B(5)=20 after undo, and A(3)=7, A(5)=11 after explicit restore. The error does not undo itself. A final class-only change to `x * weight + 101` distinguishes a real restore from a stale instance method. Restoring the fixture class returned 7 again. These are controlled eager tensor checks, not a service drain, model quality comparison, memory measurement, or performance result. Raw logs, private driver and site identifiers are omitted. AI assistance: DeepSeek Harness with OpenAI’s coding model helped prepare the validation and summarize observations.
