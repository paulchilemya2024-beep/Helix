# Lesson 2 - CPU computation and the baseline (v0.2)

## Why CPU first?

Before writing a GPU kernel, we need independently testable expected results.
Our scalar CPU implementation is the reference against which we can compare
future optimizations. We use C++ loops, not NumPy, BLAS, or a tensor framework.

## 1. Elementwise operations

Add and scale traverse contiguous memory linearly. We validate shapes once,
then access data()[i] without repeating a multidimensional bounds check.
Time complexity is O(N). Result storage also takes O(N). The CPU loads values
into registers, performs arithmetic, and stores the results; compiler
optimizations and exact instructions depend on the build.

Dot product multiplies corresponding vector values and accumulates their sum
in a float. Example: [1,2,3] dot [4,5,6] = 32.
Floating-point addition is not exactly associative. Future parallel reductions
may produce slightly different rounding, so compare with an appropriate tolerance.

## 2. Matrix multiplication

For A of shape M x K and B of shape K x N, C has shape M x N.
Each output entry is a dot product of a row of A and a column of B.

```text
A = [1 2 3]    B = [ 7  8]    C = [ 58  64]
    [4 5 6]        [ 9 10]        [139 154]
                   [11 12]
```

C[0,0] = 1*7 + 2*9 + 3*11 = 58.

Open src/cpu.cpp. The loop order is i, j, p. For each output element,
the two input addresses are x[i*K+p] and y[p*N+j]. Runtime is O(M*K*N).
As p increases, A is accessed sequentially, but B jumps by N floats.
That often reduces spatial locality: a CPU's cache works in lines containing
multiple consecutive bytes. We will test alternative loop orders in v0.3
instead of assuming they are faster.

Transpose explicitly copies values to new row-major storage. For a 2 x 3
matrix the result has shape 3 x 2. It is not the same operation as reshape:
reshape keeps the physical order; transpose changes the order.

## 3. Benchmark lab

Compile Release, run helix_benchmark, and record the size, median duration,
estimated GFLOPS, compiler and machine. The example warms up once, measures
five repetitions, and consumes each output after timing. It includes output
allocation/initialization; it excludes input generation and checksum.
The conventional operation estimate is 2*N^3 floating-point operations.
Reported speed depends on hardware, compiler and system load.

Optional assembly inspection with GCC, from the repository root:

```powershell
g++ -std=c++20 -O2 -I include -S -masm=intel src/cpu.cpp -o build/cpu.s
```

Open build/cpu.s. Find the mangled matmul symbol; look for load, multiply,
add and branch instructions. The exact instructions depend on compiler
optimization and target flags. This is inspection, not hand-written assembly.

## Exercises before v0.3

1. Implement a new cpu::sum(Tensor) using a flat pointer and a scalar
   accumulator. Add a test for positive and negative values.
2. Predict which B indices are accessed in the inner loop for a 3 x 2
   matrix, then trace the addresses by hand.
3. Explain why the inner loop touches different cache lines as N grows.
4. Sketch a loop order that accesses B rows sequentially; don't replace
   the existing baseline yet.

## Checkpoint questions

- Why do we validate shapes outside the inner loop?
- Can we multiply a 2 x 3 matrix and a 2 x 3 matrix? Why?
- Why is a naive matrix multiply O(N^3) for square inputs?
- What is the difference between memory alignment and cache locality?
- Why do we measure a Release build instead of comparing Debug timings?
