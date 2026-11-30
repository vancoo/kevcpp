# SenseNova Loop Vulkan service evaluation

Experimental results, 2026-11-29. The SenseNova Vulkan backend is an isolated
plugin built against llama.cpp revision `5fa320cce175c509772afbc0457cf16d8cd2c97c`;
it does not replace the regular Vulkan plugin.

## Setup

- Model: `SenseNova-Loop-9B-Q4_K_M.gguf`, 5.41 GiB.
- Device: AMD Radeon 8060S, Vulkan; the service log reports 58/58 layers
  offloaded, including a 4861.38 MiB Vulkan model buffer. Some computation
  and buffers may still use the host.
- Service: `--backend sensenova-vulkan --threads 16 --ctx 8192
  --max-concurrency 1 --prefix-capacity 1 --n-batch 128 --n-ubatch 128`.
  Flash attention was set to auto. Global and question-local prefix copies
  were unavailable; complete prompts were recomputed for each candidate.
- JevBench public original, easy and hard datasets, in that order (72 + 48 +
  111); SHA256 `dc3995d8ae1e2fc8e81ce38431add509eb8bb39b85aadfd0c7c32079382dde51`.
- Serial HTTP requests, no candidate-order ensemble; latencies include the
  client request and response. One run only, following a service smoke test.

## Results

| Run | Correct | Valid | Failures | P50 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| kevcpp HTTP service | 190/231 (82.25%) | 231 | 0 | 1.725 s | 14.147 s |
| Earlier isolated Vulkan scorer | 189/231 (81.82%) | 231 | 0 | 1.652 s | 13.511 s |

The isolated scorer was not a service endpoint and used flash attention off.
Of the 231 cases, predicted decisions and correctness matched on 230. The
remaining case was correct only in the service run. Returned probabilities
changed on 212 cases. These runs do not establish numerical equivalence or a
repeatable accuracy or latency difference. Historical IK BitNet (70/231, eight
failures) and CPU Qwen results are different models and settings and cannot be
used as controlled speed or accuracy comparisons.

The service handled a combined choice, score, bare noul, and criteria-based
noul smoke request. Standalone plugin ABI and real-model tests passed 2/2;
host prefix and factory tests passed. These tests do not establish general
model numerical correctness, peak-memory bounds, or production reliability.

Results: `build/sensenova-service-jevbench-231-20261129.json`; service log:
`build/sensenova-service-20261129.err.log`. These build artifacts are not
tracked. The earlier scorer result is
`E:/snvk-build/prompt-scorer/sensenova-vulkan-231-20261128.json`.

## Reproduction

Build the plugin as documented in `cmake/sensenova/README.md` and the host with
`cmake --build build --config Release --target main_server`. Place the plugin
on the dynamic library search path. For example, with the plugin in the
working directory:

```powershell
E:/van/projects/kevcpp/build/bin/Release/kevcpp.exe --model "D:/Users/gaozq3/Downloads/SenseNova-Loop-9B-Q4_K_M.gguf" --backend sensenova-vulkan --port 18991 --threads 16 --ctx 8192 --max-concurrency 1 --prefix-capacity 1 --n-batch 128 --n-ubatch 128
```

In a separate PowerShell session, with the public JevBench package available:

```powershell
$env:JEVBENCH_DIR = "E:/van/projects/kevcpp/data/jevbench/pkg/jevbench-main"
$env:KEV_ENDPOINT = "http://127.0.0.1:18991/v1/systemone"
$env:KEV_RESULTS = "E:/van/projects/kevcpp/build/sensenova-service-jevbench-231-20261129.json"
python tools/run_jevbench_kevcpp.py data/jevbench/pkg/jevbench-main/datasets/public/original.jsonl data/jevbench/pkg/jevbench-main/datasets/public/easy.jsonl data/jevbench/pkg/jevbench-main/datasets/public/hard.jsonl
```

Stop the service after the run. An explicit context budget is checked only
after allocation, and is not a peak-memory limit; the default for this backend
is an unbudgeted fixed context. See the plugin README for other limitations.
