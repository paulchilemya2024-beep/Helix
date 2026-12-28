# Lesson 5 — GPU memory, shared memory, and tiled matrix multiplication

## Why optimize?
The naive CUDA kernel assigns one output element to a thread. Each thread
repeatedly reads A and B from global device memory. The data is reused across
nearby threads, but the kernel does not explicitly stage that reuse in shared
memory. Caches may already reduce some traffic. v0.5 preserves the naive
kernel and introduces a second implementation for measurement.

## The GPU memory hierarchy
Registers are private to threads, shared memory is explicitly accessible by
threads in one block, and global memory is reachable by all blocks. Shared
memory is limited and fast compared with uncached global memory. The GTX
1650 executes groups of 32 threads called warps. Neighboring threads that
access consecutive addresses can allow coalesced global-memory transactions.
Data layout, alignment and GPU architecture influence actual transactions.

## Tiling
The kernel launches blocks with 16x16 = 256 threads. Each block computes
one 16x16 output tile at a time; the kernel uses a grid-stride tile loop.
For each group of 16 values along K, each thread loads one A value and one B
value into shared arrays left[16][16] and right[16][16]. Each thread
then reuses the shared tiles to accumulate one output element in a register.
The two arrays require 2*16*16*sizeof(float) = 2048 bytes per block.

The first __syncthreads() ensures every cooperative load finishes before
any thread uses the tiles. The second prevents any thread from overwriting
shared values for the next K tile before its peers finish using them.
All threads must participate in these barriers, including threads covering
the output boundary. Invalid input elements are padded with zero and
output stores are guarded by row < M and col < N.

For a 16x16 full output tile and one full K tile, the naive algorithm
expresses 2*16*16*16 = 8192 input float loads across threads. The tiled
algorithm stages 2*16*16 = 512 input values and reuses them in shared memory.
These are algorithmic counts, not measured DRAM transactions: caches and
compiler optimization matter. Arithmetic work remains O(M*K*N).

## Benchmark and correctness
Run both implementations with the same input and CPU reference. Warm up each
operation. Record the median of five trials. Resident measurements exclude
initial host-to-device and final device-to-host copies but include result
allocation and synchronization. End-to-end measurements include uploads,
operation and download, but exclude input creation, subsequent validation
and object destruction after the timing stop. See v0.5-gpu-benchmark.md.
Do not call wall-clock API timing isolated kernel throughput.

## Lab
1. For M=33, K=67, N=35 calculate the number of output tiles and K steps.
2. Explain why a thread outside the output dimensions must still reach both
   barriers. What happens if it exits early?
3. Compute the shared memory usage for tile sizes 8, 16 and 32.
4. Predict which GPU timings are most sensitive to PCIe transfer overhead.
5. Compare 16x16 with 8x8 in a scratch branch, preserving the original.
   Verify odd matrix dimensions before recording performance.

## Next
Learn CUDA events (isolated device timing), CUDA streams, asynchronous
transfers with pinned host memory, and Nsight profiling. Do not infer measured
cache hit rates, occupancy, coalescing efficiency or bandwidth from these
wall-clock results alone.
