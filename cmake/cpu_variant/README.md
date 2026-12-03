# Windows CPU variant experiment

This opt-in build is separate from the normal build. It produces complete,
statically linked CPU plugins, a llama-free dispatcher and a llama-free probe.
It does not change GPU plugin registration or the normal CPU build.

supported platforms: Windows x64 MSVC and Linux x86_64 GCC/Clang. On Linux the
dispatcher is built directly from the cross-platform `kev_cpu_dispatch.cpp`
(no build-tree feature-check substitution); the dispatcher, probe, and
candidates keep the same contracts, file names (`libkev-backend-cpu.so`,
`libkev-backend-cpu-{x64,avx2,avx512}.so`, `kev-cpu-variant-probe`), and
`KEV_CPU_VARIANT` semantics. On Linux the default `auto` set tops out at
AVX2 (the AVX-512 candidate is opt-in via `KEV_CPU_VARIANT=avx512`): on Zen 5
it adds no measurable Q8_0 throughput and flips one near-tie question
(119 vs 120/231). The MSVC-specific ctest suite runs on Windows
only; on Linux validate with the replay/full benchmark acceptance instead.

Configure and build each variant with MSVC x64. Set `KEV_VARIANT_OUTPUT_DIR`
to the same absolute directory in all three builds; Visual Studio adds `Release`.
For example, from the repository root:

```powershell
cmake -S cmake/cpu_variant -B build/cpu-x64 -A x64 -DKEV_CPU_VARIANT=x64 -DKEV_VARIANT_OUTPUT_DIR=E:/cpu-package
cmake --build build/cpu-x64 --config Release --target kev-cpu-candidate kev-cpu-dispatch kev-cpu-variant-probe test_cpu_dispatch test_cpu_features test-cpu-bad test-cpu-bad-abi
cmake -S cmake/cpu_variant -B build/cpu-avx2 -A x64 -DKEV_CPU_VARIANT=avx2 -DKEV_VARIANT_OUTPUT_DIR=E:/cpu-package
cmake --build build/cpu-avx2 --config Release --target kev-cpu-candidate
cmake -S cmake/cpu_variant -B build/cpu-avx512 -A x64 -DKEV_CPU_VARIANT=avx512 -DKEV_VARIANT_OUTPUT_DIR=E:/cpu-package
cmake --build build/cpu-avx512 --config Release --target kev-cpu-candidate
ctest --test-dir build/cpu-x64 -C Release --output-on-failure
```

Linux equivalent (all three variants share `KEV_VARIANT_OUTPUT_DIR`):

```bash
cmake -S cmake/cpu_variant -B build/cpu-x64 -DKEV_CPU_VARIANT=x64 -DKEV_VARIANT_OUTPUT_DIR=/tmp/cpu-package
cmake --build build/cpu-x64 --target kev-cpu-candidate kev-cpu-dispatch kev-cpu-variant-probe
cmake -S cmake/cpu_variant -B build/cpu-avx2 -DKEV_CPU_VARIANT=avx2 -DKEV_VARIANT_OUTPUT_DIR=/tmp/cpu-package
cmake --build build/cpu-avx2 --target kev-cpu-candidate
cmake -S cmake/cpu_variant -B build/cpu-avx512 -DKEV_CPU_VARIANT=avx512 -DKEV_VARIANT_OUTPUT_DIR=/tmp/cpu-package
cmake --build build/cpu-avx512 --target kev-cpu-candidate
```

Deploy `kev-backend-cpu.dll`, `kev-cpu-variant-probe.exe`, and the desired
`kev-backend-cpu-{x64,avx2,avx512}.dll` files together. Include x64 for
fallback. Each candidate includes one independent static llama/ggml; only the
selected one is loaded in the host process. The helper probes candidates in
separate processes before the dispatcher loads the winner. The dispatcher must
not be used in a process already containing another llama implementation.
The helper checks the ABI fields as well as running the KAT, but the legacy
by-value ABI cannot safely negotiate differently sized return structures. Build
the dispatcher, helper, and candidates from the same source revision.

Selection uses CPUID plus OS XCR0 state and then the full existing F32/Q8_0
matrix KAT. It tries AVX512, AVX2, then x64, not benchmark-based ranking.
`KEV_CPU_VARIANT=auto` is the default; `x64`, `avx2`, or `avx512` require that
exact candidate to pass, with no fallback. Missing helper, no valid candidate,
invalid override, timeout, or failed KAT fails closed. No `off` mode bypasses
the gate. The files must be trusted and not changed during probing/loading;
this is not an adversarial code-signing or TOCTOU protection mechanism.

Only ggml-cpu receives `/arch:AVX2` or `/arch:AVX512`; the rest of each
candidate, the dispatcher, and the probe use the MSVC x64 SSE2 baseline.
The dispatcher requires SSE3, SSSE3, SSE4.1/4.2, MOVBE, POPCNT, FMA,
F16C, AVX, AVX2, BMI1/2, LZCNT and OS AVX state for both optimized
variants; AVX512 additionally requires F/CD/DQ/BW/VL and OS ZMM state.
Advanced GGML ISA options and extra backends are rejected. The vendored Q8
AVX-VNNI fast path is also disabled in these variants. Global architecture
flags, response files and compiler CL/_CL_ environment options are rejected;
CL/_CL_ are checked again at build time. Use a trusted standard MSVC toolchain
and build environment: custom toolchain files, injected MSBuild properties or
edits to generated project files are outside this check. Compiler launchers and
`CMAKE_VS_GLOBALS` are rejected. The experiment generates a build-tree copy of
the shared dispatcher with its stricter feature check substituted; changes to
the dispatcher's feature requirements must be kept in sync with this copy.

KAT only covers its tested tensor types, shapes and thread counts. It does not
prove model accuracy, performance, all kernels, or portability across machines.
The separate BitNet and GPU plugins are not covered by this experiment.
