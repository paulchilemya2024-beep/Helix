# Lesson 4 — CUDA foundations

## Why CUDA now?
The v0.2 CPU baseline gives known expected answers. v0.3 introduced memory
locality, vector lanes and independent output rows. CUDA generalizes data
parallelism to many threads on an accelerator.

The CPU is the host and the GPU is the device. A host Tensor lives in RAM;
DeviceTensor owns memory returned by cudaMalloc. Its pointer must not be
dereferenced in ordinary CPU code. cudaMemcpy explicitly transfers bytes
between host and device; cudaFree releases device memory. The RAII destructor
releases the allocation and move operations transfer ownership without a copy.
The preview assumes one current device and does not provide multi-GPU support.

## Threads, blocks, grids
A kernel is a GPU function declared __global__. We launch it with a grid of
blocks and 256 threads per block. Each CUDA thread computes a global index:
```cpp
size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
```
For 1027 values, 5 blocks of 256 threads launch 1280 logical threads. Threads
with i >= 1027 must not access memory. Grid-stride loops let the kernel cover
larger arrays even when the number of blocks is capped. A warp is a group of
32 threads on the GTX 1650; they execute instructions in SIMT fashion.

## GPU matrix multiplication
Flatten the M*N output into a 1D index. Each output thread computes one
row-column dot product: row = index/N, col = index%N. Adjacent threads
usually update adjacent output columns. No shared-memory tiling yet.
Floating-point rounding can differ from CPU results, so compare within
absolute/relative tolerances rather than assuming identical bits.

## Synchronization and testing
A launch can return before work completes. cudaGetLastError checks launch
errors, and cudaDeviceSynchronize waits and reports runtime failures.
Helix uses synchronous calls for clarity in this milestone. Transfers,
allocation, and synchronization cost time; a GPU can be slower for small
inputs. Avoid claiming any GPU speedup without measurements.

## Lab
1. In the x64 developer shell, build with HELIX_ENABLE_CUDA=ON and architecture
   75; run the CUDA tests on the GTX 1650. A skip is not a pass.
2. Predict the global index for block 2, thread 17, block size 256.
3. For 1027 elements, determine launched blocks and unused logical threads.
4. Write a vector-subtraction kernel by adapting add_kernel, including a
   bounds guard or grid-stride loop, and compare it with CPU results.
5. Explain why passing a host pointer directly to an ordinary CUDA kernel
   cannot replace an explicit device upload with these allocations.

The six checks passed on a GTX 1650 with CUDA 13.5. See v0.4-gpu-validation.md.
Compile and run the tests on other hardware before claiming support there. v0.5 adds tiled shared memory and compares wall-clock timings. CUDA events,
profiling and streams remain subsequent work.
