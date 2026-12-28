# Lesson 1 - Memory, pointers, and ownership (v0.1)

## Why start with memory?

Every CPU or GPU kernel needs addresses of its input and output. Before we
write CUDA, we must understand who owns those addresses and how values are laid
out. Otherwise, memory leaks, invalid pointers and unnecessary transfers will
be hard to diagnose.

## 1. Stack, heap, pointers

```cpp
float local = 7.0f;
float* pointer = &local;
*pointer = 9.0f;
```

The pointer contains the address of local, not its value. Dereferencing it
reads or writes the object. Automatic local variables are commonly stored on
the stack (the optimizer may use registers or eliminate them). A heap
allocation can outlive the scope that requests it if ownership is transferred.

Open include/helix/buffer.hpp and src/buffer.cpp. The Buffer object contains a
count and a smart pointer; the float values live in a separate allocation.
For N floats, we reserve N * sizeof(float) bytes. On our target machine float
is 4 bytes, so 6 floats occupy 24 bytes.

## 2. Alignment and lifetime

The aligned overload of operator new[] reserves storage starting at a
64-byte boundary. That is a deliberate choice for future cache/SIMD work;
alignment alone does not guarantee faster code. We start the lifetime of
zero-initialized float objects with uninitialized_value_construct_n. Because
float is trivially destructible, we can release the allocation directly with
the matching aligned operator delete[].

We check count * sizeof(float) before multiplying. Otherwise integer wrap
could allocate fewer bytes than expected and cause out-of-bounds writes.

## 3. RAII, copy and move

RAII binds a resource's lifetime to a C++ object. The unique_ptr's custom
deleter runs automatically when its owner is destroyed. We do not need to
remember free() in every error path.

Copying Buffer allocates a second block and copies the values; mutating that
copy must not change the original. Moving transfers the pointer without
copying the float elements and sets the source count to zero. Copy assignment
constructs a replacement first and swaps only after construction succeeds.
This keeps the original intact if allocation fails.

## 4. Tensor shape and strides

A tensor with shape [2,3] stores six values in row-major order:

```text
logical:  [1 2 3]        physical: [1][2][3][4][5][6]
          [4 5 6]         index:    0  1  2  3  4  5
strides:  [3,1]
```

An element at row 1, column 2 is at offset 1*3 + 2*1 = 5.
For float on this machine its byte offset is 5*4 = 20.
In general, offset = sum(index[i] * stride[i]).
For shape [2,3,4], strides are [12,4,1].
Pointer addition already scales by sizeof(float): data + 5 points to
the sixth float, not five bytes beyond the base.

Tensor stores shape and strides as metadata and Buffer owns the elements.
Reshape recalculates metadata, keeping the same allocation as long as
the product of the dimensions does not change. The checked at() method
validates indices before doing pointer arithmetic.

## Lab

1. Build and run helix_demo. Check the difference between successive
   printed addresses and confirm base_address mod 64 equals zero.
2. In a scratch copy of the demo, create a 2 x 3 x 4 tensor. Print its strides
   and predict the offset of [1, 1, 2] before calling offset().
3. Copy a tensor, mutate its copy and print both values. Move it, compare
   pointer addresses and observe the moved-from tensor's size.

## Checkpoint questions

- What does a pointer store? What does dereferencing it mean?
- Why does data() + 1 advance four bytes here?
- Why is using a pointer after its Buffer is destroyed undefined behavior?
- What's the difference between copying and moving a tensor?
- Why is reshape inexpensive compared with copying the tensor?
