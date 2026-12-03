# IK backend

This is an independent CPU-only build against ik_llama.cpp revision
`1180df7edc2349470b651b64cade01341b52e0af`. It does not alter the root build.
Set `KEV_IK_SOURCE` to the clean pinned checkout and `KEV_IK_TEST_MODEL` to the
BitNet GGUF path when configuring:

```powershell
cmake -S cmake/ik -B build/kev-ik -A x64 -DKEV_IK_SOURCE="<ik-source>" -DKEV_IK_TEST_MODEL="<model.gguf>"
cmake --build build/kev-ik --config Release
ctest --test-dir build/kev-ik -C Release --output-on-failure
```

Place the resulting `kev-backend-ik.dll` beside a plugin-enabled kevcpp host.
The reference test links IK into a separate process; the plugin host does not
link another llama implementation. Only BitNet architectures are accepted.
GPU offload, unmerged LoRA, hidden-only contexts, and multi-sequence batched
decode are unsupported. Split GGUF models are rejected for automatic budgets.
With `n_gpu_layers=0`, the host's `moe_offload` setting is ignored. Failed
initialization can be retried on the same handle; a successful initialization
must be destroyed before starting another.

IK exposes final normalized hidden states through a graph evaluation callback
while logits mode remains enabled. This is checked against native IK embeddings
and logits on the configured model, including output rows across microbatches.
The callback may affect performance; no throughput validation is implied.
For logits and hidden states, nonnegative indices identify marked batch rows;
negative indices count marked output rows backwards (`-1` is the last output).

Budget measurements are conservative: IK counts its output buffer as context
memory, so this plugin includes it even though the kevcpp budget excludes output.
They bound the initial measured buffers, not later allocations or peak memory.
The observed target-model test uses flash attention; models that force it off
may use finer alignment than the budget search and receive a smaller context.
The budget search retries smaller contexts when IK returns null, including
when the selected context cannot be recreated. A null return can also indicate
a configuration or model error, not just allocation failure. The binary search
assumes smaller configurations are more likely to initialize and consume no
more memory; transient or non-monotonic failures can yield a smaller result or
failure even if another configuration might work.

IK's unified KV cache shares `n_ctx` cells across all sequences. The reported
`n_ctx_seq_capacity` is a theoretical upper bound for one sequence, not a
reservation: simultaneous sequences and fragmentation can cause a decode to
fail earlier. The host uses this value to reject overly long prompts, but that
check does not guarantee sufficient shared space. Decode requests must append
after the target sequence's highest existing position; clear the sequence before
restarting it. A KV-slot failure rolls back the attempted appended range after
synchronization. Other decode failures, exceptions during decode, or a failed
rollback poison the context, which must be destroyed and recreated. The rollback
is tested for the target BitNet model, not all possible IK internal failures.

Copy versus independent-prefix comparisons matched for tested physical KV
placement. Different placements produced a substantial logit difference even
without copying; the mechanism and impact on real workloads remain unverified.
The model reports missing pre-tokenizer metadata and IK warns of degraded
generation quality. Neither issue is resolved by this plugin.
