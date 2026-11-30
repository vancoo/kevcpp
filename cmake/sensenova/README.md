# Experimental SenseNova adapters

These standalone plugins are experimental. Use a current plugin-enabled
kevcpp host and choose the hardware with `--backend cpu`, `--backend cuda`, or
`--backend vulkan` (`cpu` is the default). The host reads GGUF
`general.architecture` and routes `sensenova_loop` to the corresponding
`sensenova-cpu`, `sensenova-cuda`, or `sensenova-vulkan` plugin. Other
architectures keep the requested backend; this is model adaptation, not
automatic hardware selection. `cuda0` is also routed to SenseNova CUDA.
`gpu`/`llamacpp-gpu` is the HIP backend and is rejected for SenseNova. For
these hardware choices, an unreadable or invalid GGUF metadata section fails
selection.

The host's `main_server` target enables plugin loading, but does not build
these plugins. Build and deploy the separate plugin for each hardware choice:
`kev-backend-sensenova-cpu`, `kev-backend-sensenova-cuda`, or
`kev-backend-sensenova-vulkan` (Windows `.dll`, Linux `lib*.so`). Place it
where the platform's dynamic loader can find it, for example beside the host
on Windows or in `LD_LIBRARY_PATH` on Linux, with its runtime dependencies.
Keep the ordinary CPU, CUDA and Vulkan plugins under their own names; do not
replace them. If the selected plugin cannot load or the requested GPU cannot
initialize, startup fails rather than routing to another hardware backend.
The startup log reports the selected internal backend.

Configuration downloads the upstream codeload archive for revision
`5fa320cce175c509772afbc0457cf16d8cd2c97c` and verifies its SHA256
`8702652d3f3d2868f1794724f57584e629703dfc1854ed476b2678301408bb13`.
For offline use, set `KEV_SENSENOVA_ARCHIVE` to that same archive. It is
extracted into the build directory, and the entire extracted tree is checked
against a pinned fingerprint on each configuration. Do not edit it; use a
fresh build directory if verification fails. Changes after configuration are
not checked until the next configuration.

On Windows, with Visual Studio and the Vulkan SDK installed:

```powershell
cmake -S cmake/sensenova -B E:/snkev2-build -A x64 -DKEV_SENSENOVA_TEST_MODEL="D:/Users/gaozq3/Downloads/SenseNova-Loop-9B-Q4_K_M.gguf"
cmake --build E:/snkev2-build --config Release --target kev-backend-sensenova-vulkan test_sensenova_plugin --parallel 8
ctest --test-dir E:/snkev2-build -C Release --output-on-failure
```

For CPU, use a separate build directory; no GPU SDK is needed:

```powershell
cmake -S cmake/sensenova -B E:/sncpu-build -A x64 -DKEV_SENSENOVA_DEVICE=CPU -DKEV_SENSENOVA_TEST_MODEL="D:/Users/gaozq3/Downloads/SenseNova-Loop-9B-Q4_K_M.gguf"
cmake --build E:/sncpu-build --config Release --target kev-backend-sensenova-cpu test_sensenova_plugin --parallel 8
ctest --test-dir E:/sncpu-build -C Release --output-on-failure
```

The CPU plugin requires `n_gpu_layers` to be zero, keeps weights, KV and
operations on CPU, and does not build or load GPU backends. The server rejects
an explicitly nonzero `--gpu-layers` for CPU backends. Builds may use the
build machine's CPU instruction set; verify compatibility before distributing
the plugin to a different machine.

On Linux with CUDA 12.8, use a separate build directory and explicitly select
the same toolkit for both the compiler and libraries:

```sh
cmake -S cmake/sensenova -B build-sensenova-cuda -DKEV_SENSENOVA_DEVICE=CUDA -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-12.8 -DKEV_SENSENOVA_TEST_MODEL=/path/to/SenseNova-Loop-9B-Q4_K_M.gguf
cmake --build build-sensenova-cuda --target kev-backend-sensenova-cuda test_sensenova_plugin --parallel 8
ctest --test-dir build-sensenova-cuda --output-on-failure
LD_LIBRARY_PATH="$PWD/build-sensenova-cuda${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" build/bin/kevcpp --backend cuda --model /path/to/SenseNova-Loop-9B-Q4_K_M.gguf
```

Adapt the host binary path and CUDA toolkit path to the installation. A build
using nvcc 12.8 with libraries discovered from CUDA 13.0 compiled but failed
to load with an unresolved CUDA symbol. Check the selected toolkit and run
`ldd -r` on the resulting plugin when multiple toolkit versions are installed.
Build the host separately with plugin support enabled.
The same host invocation can select `--backend cpu` or `--backend vulkan`
after the matching SenseNova plugin has been built and deployed.

Omit `KEV_SENSENOVA_TEST_MODEL` for the ABI-only test. The model test loads the
full model and, for GPU builds, requires a real GPU of the selected type. The Windows Vulkan DLL
privately links static llama/ggml libraries but requires the Vulkan loader and
MSVC/OpenMP runtimes; the Linux CUDA plugin requires its matching CUDA runtime.

## Limits

- Nonempty sequence copy is disabled and the sequence-memory capability is not
  advertised. On AMD 8060S, the pinned hybrid backend gave different logits
  after a copied recurrent prefix versus independently decoded prefixes. Empty
  source copy clears the destination; full clear is available. Self-copy is a
  no-op. Do not use this plugin where live prefix copying is required.
- Only single-sequence append decoding is implemented. Positions must append
  exactly to the tracked sequence length. The unified KV pool is shared, so
  the reported per-sequence capacity is not a guarantee for every sequence at
  once. A recoverable decode failure attempts to clear its entire target
  sequence; if clearing fails, or on a fatal failure or an exception during
  decode, the context is poisoned and must be recreated.
- CUDA and Vulkan require a nonzero `--gpu-layers`; the server defaults to all
  layers for these hardware choices. This does not guarantee that every
  operation or buffer is on the GPU.
- Only `sensenova_loop` models with an LM head are supported. Active LoRA, MoE
  expert offload, batch/multi-sequence decode, and hidden-only mode are unsupported.
- The optional chat metadata extension returns the GGUF default chat template
  and BOS/EOS token pieces. A missing template is an error.
- An explicit `kv_budget_bytes` checks the initialized fixed `n_ctx` context's
  KV and recurrent buffers across devices; an oversized context is rejected,
  not resized. The check happens after allocation and excludes model, output,
  compute, later allocations and transient peaks, so it is not a hard memory
  limit. Automatic budgeting is rejected. For an unbudgeted fixed context, set
  `kv_budget_bytes=0` and `kv_budget_auto=0` through the plugin ABI.
  The server defaults to an unbudgeted fixed context for this backend;
  `--kv-budget-bytes` requires a positive value and only performs the post-allocation check.
- The server defaults to `--moe-mode vram` for this backend; an explicit
  `--moe-mode ram` is rejected rather than silently changed.
- The Vulkan device check matches ggml descriptions against physical device
  names, rejects ambiguous GPU/non-GPU name collisions, and rejects
  `GGML_VK_VISIBLE_DEVICES`. It was tested on one integrated AMD GPU only.
  The CUDA adapter selects the first visible CUDA GPU and rejects
  `GGML_CUDA_DEVICES`; use `CUDA_VISIBLE_DEVICES` to control visibility. It was
  tested on one RTX 5090 D. GPU errors below the exception boundary may abort
  the process rather than returning a recoverable error.
- The smoke test covers selected logits and finite hidden reads, append checks,
  and rejected copies, but does not establish numerical parity, task accuracy,
  failure injection, or service compatibility.
