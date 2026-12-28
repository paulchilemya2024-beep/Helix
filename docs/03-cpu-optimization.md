# Lesson 3 — CPU caches, SIMD, and threads

## Why optimize now?
We preserve the v0.2 i-j-k algorithm as a correctness reference. The operation
count remains approximately 2*M*K*N. The goal is to spend less time waiting for
memory and use more hardware execution capacity.

## Cache locality
For row-major B (K x N), B[p*N+j] advances N floats each time p changes.
With N=512 that is 2048 bytes on a 4-byte-float system. The i-k-j loop fixes p
and streams across j, so B and C addresses are consecutive. We reuse
A[i*K+p] for every column. The output must initially be zero. This changes
memory-access patterns, not Big-O. Use hardware counters before attributing
all differences to cache misses.

## SIMD
The __m128 type holds four 32-bit floats. _mm_set1_ps broadcasts an A value,
_mm_loadu_ps reads four consecutive B/C values, _mm_mul_ps multiplies lanes,
_mm_add_ps adds them, and _mm_storeu_ps writes them back. Unaligned loads are
needed because every row start is not necessarily 16-byte aligned even if the
allocation is aligned to 64 bytes. Remaining columns use scalar arithmetic.
x86-64 guarantees SSE support; other targets use scalar code. The compiler
may auto-vectorize the cached implementation as well.

## Threads
Each jthread owns a disjoint output row range; shared inputs are read-only.
There is no data race, so no lock is needed. Adjacent rows can still share
cache lines (false sharing). Threads join before returning. Creating threads
has overhead, especially for smaller matrices. Workers are capped at 32 and
the number of rows.

## Lab
1. Run the Release benchmark for baseline, cached, simd and parallel4.
2. Draw four SIMD lanes and three scalar tail elements for N=7.
3. Predict how 13 rows are split among four workers.
4. Compare 1, 2, 4 and 8 workers. Why might more threads be slower?
