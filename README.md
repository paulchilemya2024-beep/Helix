# Helix

An educational C++20 high-performance computing engine, built from first principles.
The goal is to understand what happens beneath tensor-library abstractions before
optimizing CPU code and eventually writing CUDA kernels.

## Current milestone: v0.5.0

| Milestone | Status | Features |
| --- | --- | --- |
| v0.1 | Implemented | Aligned heap buffer, RAII, deep copies and moves, dense tensor shapes and strides, checked indexing, reshape |
| v0.2 | Implemented | Scalar CPU add, scale, dot, transpose, rectangular matrix multiply, demo, benchmark, unit tests |
| v0.3 | Implemented | Cache-friendly i-k-j matrix multiply, x86 SSE vectorization, row-parallel CPU execution, comparative benchmark |
| v0.4 | Implemented — GTX 1650 validated | Move-only device tensors, explicit host/device copies, add, scale, naive matrix multiply |
| v0.5 | Implemented — GTX 1650 validated | 16x16 shared-memory tiled matmul, guarded edge tiles, resident and end-to-end benchmarks |
| Next | Planned | CUDA event timing, profiling, streams and asynchronous transfers; then Python bindings and tensor-expression compiler |

## Build and run on Windows

Use PowerShell from the repository root with a C++20-capable GCC (g++) on PATH:

```powershell
.\scripts\build.ps1 -Configuration Debug
.\build\Debug\helix_demo.exe
.\scripts\build.ps1 -Configuration Release
.\build\Release\helix_benchmark.exe
```

The script compiles three executables and runs the tests. If local script execution
is restricted, run it in a process with a temporary execution policy:
`powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\build.ps1`.
This does not change the machine-wide execution policy.

## CMake alternative (Windows/Linux)

Requires CMake 3.20+ and a C++20 compiler. Open a compiler-configured terminal.

```sh
cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake --config Release
ctest --test-dir build/cmake -C Release --output-on-failure
```

## Example

```cpp
#include "helix/cpu.hpp"

auto a = helix::Tensor::from_values({2, 3}, {1, 2, 3, 4, 5, 6});
auto b = helix::Tensor::from_values({3, 2}, {7, 8, 9, 10, 11, 12});
auto c = helix::cpu::matmul(a, b);
// c is [[58, 64], [139, 154]]
```

## Learning path

Read [Lesson 1: Memory and tensors](docs/01-memory.md) and then
[Lesson 2: CPU computation](docs/02-cpu.md) and [Lesson 3: CPU optimization](docs/03-cpu-optimization.md). Run the demo while reading.
Each lesson includes a practical exercise and reasoning questions to answer
before moving on to SIMD.

## Design and limits

- Dense, contiguous float tensors with positive extents; no scalar/empty
  tensors, broadcasting, slicing, strided views, or automatic differentiation yet.
- Buffer owns aligned storage; copies allocate separate storage, moves transfer
  ownership. Reshape changes metadata without copying elements.
- Checked public indexing; kernels use raw pointers after validating shapes.
  A pointer returned by data() must not outlive the owning tensor.
- The original naive i-j-k matrix multiply remains as a reference. The new alternatives use sequential B/output rows, explicit four-float SIMD on x86-64 (scalar fallback elsewhere), and disjoint output rows per worker. Compiler auto-vectorization may also occur.
- Benchmark reports median wall-clock time including result allocation, not
  an isolated kernel throughput measurement. The GFLOPS estimate uses 2*N^3.
- CUDA is optional and disabled by default; the backend uses synchronous operations on the current device and was verified on a GTX 1650 using NVCC 13.5.
- No license selected yet. Choose a license before public distribution.

## CUDA build

Use an x64 Visual Studio Developer PowerShell or a CUDA-compatible Linux
compiler with nvcc and CMake available. The GTX 1650 has compute capability
7.5 (sm_75); override CMAKE_CUDA_ARCHITECTURES for other GPUs.

```powershell
cmake -S . -B build/cuda -DHELIX_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/cuda --config Release
ctest --test-dir build/cuda -C Release --output-on-failure
```

Read [Lesson 4: CUDA foundations](docs/04-cuda.md).
A CUDA test reporting SKIP means no device was found, not that GPU correctness
was verified. See [GTX 1650 validation evidence](docs/v0.4-gpu-validation.md) for the direct NVCC build and test results.

## GPU optimization (v0.5)

`helix::gpu::matmul` is the naive reference and
`helix::gpu::matmul_tiled` uses 16x16 shared-memory tiles.
Both operate on device tensors and synchronize before returning.

With CUDA enabled, build and run `helix_cuda_benchmark` (the binary location
depends on your CMake generator). A tested direct NVCC build path is documented
in [v0.5 GPU validation and benchmark](docs/v0.5-gpu-benchmark.md).
Read [Lesson 5: Shared memory and tiling](docs/05-gpu-optimization.md).
GPU event timing and Nsight profiling are future work; the benchmark measures
wall-clock API latency, not isolated GPU kernel time.
