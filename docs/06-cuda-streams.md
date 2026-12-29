# Lesson 6: Asynchronous CUDA, streams, and profiling

## Why this comes after tiling

Tiling reduced the time spent executing a matrix kernel. But applications
also pay for transfers, allocation, synchronization, and host-side launches.
v0.6 keeps the v0.5 implementation and measures each layer separately.

## Pageable versus pinned host memory

The OS can page ordinary host memory in and out. Pinned (page-locked) memory
allocated by cudaMallocHost remains accessible for CUDA transfers. It is
still system RAM, not VRAM. cudaMemcpyAsync with pinned buffers and a
non-default stream can permit DMA transfers to overlap GPU computation.
Allocating pinned memory is expensive and excessive pinning reduces the
memory available to the OS, so reuse allocations.

PinnedTensor owns this storage and frees it with cudaFreeHost. Its shape,
size and move-only semantics mirror DeviceTensor. A moved-from tensor
cannot be used by copy operations. The raw allocation is uninitialized.

## Streams and dependencies

Stream creates a non-blocking CUDA stream. Work within one stream executes
in submission order: upload, kernel, download. The host submits that work
without a device-wide synchronization after each kernel. Streams may execute
independently; they are not CPU threads, and concurrency is not guaranteed.

When stream B needs a result produced by stream A, record an Event after
production and call B.wait(event) before consumption. Waiting queues a
device-side dependency, not a host blocking wait. The host may synchronize
a stream or event before reading host output.

## Ownership and error handling

The async operations borrow buffers; no hidden allocation or reference
counting is used. All inputs and outputs must outlive enqueued work. Do not
move, free, mutate host inputs, or read host outputs before completion;
do not reuse device buffers in unrelated streams without dependencies.
Declare buffers before streams so stream destructors run first if an
exception unwinds the stack. Stream destruction synchronizes as a best effort,
but explicit synchronize() is required to observe completion errors.
Immediate launch errors are checked separately. The current backend is
single-device and does not permit output aliasing.

## CUDA events versus host clock

Record events in the same stream just before and after a preallocated kernel.
Synchronize the stop event and calculate elapsed_ms. This measures the GPU
timeline interval between events, excluding transfers and allocations in
our benchmark (still subject to launch scheduling, contention, and events).
A steady_clock interval around event recording, kernel enqueue and event
synchronization includes CPU submission and waiting overhead.

## Nsight Systems

The profiler captures GPU execution intervals and CUDA runtime calls.
Use the GPU kernel, memory copy and API summaries to identify expensive
operations. The exported SQLite data lets us join kernel and copy timestamps
for different streams. A positive time intersection establishes overlap in
that trace; pairwise sums are not unique elapsed time. Nsight profiling can
perturb timings, so publish unprofiled benchmarks separately.

## Lab

1. Predict what happens if the host reads a pinned download destination
   before stream synchronization.
2. Draw an event dependency between two streams. Explain why eliminating
   the wait can create a data race.
3. Compare the event and host times at N=128, 512 and 1024. What additional
   work is included in the host time?
4. Compare four independent copy-scale-copy jobs in one vs two streams.
   Why does having two copy engines not guarantee a 2x speedup?
5. Run the Nsight command in the benchmark evidence, identify which CUDA
   APIs dominate CPU time and explain why we preallocate buffers.
6. Implement an async vector subtraction with preallocated output and add
   tests for a partial block and an invalid shape.

## Next

Python bindings and a safe tensor API, followed by expression compilation.
Future improvements could use a buffer pool and higher-level lifetime
tracking instead of the explicit borrowed-buffer contract.
