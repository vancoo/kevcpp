# SenseNova Loop CUDA service evaluation

Experimental results, 2026-11-30. These are serial kevcpp HTTP service runs,
not isolated model benchmarks. The CUDA plugin uses the same pinned llama.cpp
revision and no-copy policy as the Vulkan plugin described in
`sensenova_vulkan_service_20261129.md`.

## Setup

- Model: `SenseNova-Loop-9B-Q4_K_M.gguf`, SHA256
  `5528b06c41a92d0a2413e827ab08531be56b10f881606c6659361b5da507eeed`.
- NVIDIA GeForce RTX 5090 D, Linux, driver 580.178.04, CUDA toolkit 12.8.
  The log reports 58/58 layers offloaded and a 4861.38 MiB CUDA model buffer;
  this does not mean all operations or buffers execute on the GPU. The service
  process used 6294 MiB according to `nvidia-smi` after startup.
- Original CUDA service run: `--backend sensenova-cuda --threads 16 --ctx 8192
  --max-concurrency 1 --prefix-capacity 1 --n-batch 128 --n-ubatch 128`.
  Flash attention was auto and the CUDA log reports it enabled. Live prefix
  copying was unavailable; prompts were recomputed for each candidate.
- Same 231 public original, easy, hard questions and order as the AMD run;
  dataset SHA256 `dc3995d8ae1e2fc8e81ce38431add509eb8bb39b85aadfd0c7c32079382dde51`.
  Requests were serial; client latency includes HTTP request and response.
  The original CUDA benchmark began after model startup without a separate
  warmup.

## Results

| Service and hardware | Correct | Valid | Failures | P50 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA, RTX 5090 D | 188/231 (81.39%) | 231 | 0 | 0.145 s | 0.888 s |
| Vulkan, AMD Radeon 8060S | 190/231 (82.25%) | 231 | 0 | 1.725 s | 14.147 s |

The table compares the original explicit CUDA plugin run with the explicit
Vulkan plugin run. The observed CUDA P50 is about 11.9 times faster and P95
about 15.9 times faster; hardware, OS and backend all differ. These are single
runs, not an isolated backend comparison or proof of repeatability or numerical parity.
Four predicted decisions differed: CUDA alone was correct on one and Vulkan
alone was correct on three. The cause of these differences has not been established.
The AMD run followed a service smoke test. Both runs used flash attention
auto, but automatic backend decisions and numeric paths can differ.

## CUDA Automatic Routing

In a separate CUDA service run, the host was invoked with `--backend cuda`.
The log records `hardware 'cuda' selected backend 'sensenova-cuda'` and
58/58 layers offloaded; it reports 16 threads and `n_batch=128`,
`n_ubatch=128`. On the same 231-question dataset, 231 requests were valid,
188 were correct (81.39%), and client P50/P95 were 0.146/0.890 s. This is one
additional run, not evidence of repeatability or numerical or per-question
equivalence with the original run. A per-ID comparison found identical
predictions and correctness on all 231 questions, and identical recorded
four-decimal probabilities for all 849 option values. This does not establish
equality of unrounded probabilities or logits, or repeatability on other runs.

Current hosts select the SenseNova implementation from GGUF architecture when
the user requests `cpu`, `cuda` or `vulkan`; the requested hardware is not
automatically changed. The corresponding separately built plugin and its
runtime dependencies must still be deployed. Missing plugins or GPU
initialization failures cause startup to fail. See `cmake/sensenova/README.md`
for deployment and limitations, including the absence of live prefix copying,
single-sequence append decoding, and fixed-context budget behavior.

CUDA standalone ABI and real-model smoke tests passed 2/2; the Linux host
prefix and factory tests passed. The 231 service requests exercised choice,
score and noul, but no separate combined multi-question smoke was performed.
The original service was stopped and its GPU memory released after that run.

Local, untracked artifacts for the original run:
`build/sensenova-cuda-service-jevbench-231-20261130.json` and
`build/sensenova-cuda-service-20261130.err.log`. Automatic-routing artifacts:
`build/sensenova-cuda-auto-jevbench-231-20261130.json` and
`build/sensenova-cuda-auto-service-20261130.err.log`. The isolated remote copy
is under `/home/gaozq3/work/kevcpp/sensenova-cuda-20261130/`. See
`cmake/sensenova/README.md` for build and toolkit selection details.
