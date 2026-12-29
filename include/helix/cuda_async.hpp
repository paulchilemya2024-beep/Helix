#pragma once
#include "helix/cuda.hpp"
#include <cuda_runtime_api.h>

namespace helix::gpu {

// All async APIs borrow their arguments. Keep buffers alive and do not
// change/read pending data until the stream or a completion event has finished.
// Operations assume one current CUDA device, as in the synchronous backend.
class Event;
class Stream {
public:
    Stream();
    ~Stream() noexcept;
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    void synchronize() const;
    void wait(const Event& event) const;
    [[nodiscard]] cudaStream_t native_handle() const noexcept { return handle_; }
private:
    cudaStream_t handle_ = nullptr;
};

class Event {
public:
    Event();
    ~Event() noexcept;
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    void record(const Stream& stream);
    void synchronize() const;
    [[nodiscard]] bool ready() const;
    // Both events must have been recorded and completed on the same device.
    [[nodiscard]] static float elapsed_ms(const Event& start, const Event& stop);
private:
    friend class Stream;
    cudaEvent_t handle_ = nullptr;
    bool recorded_ = false;
};

// Page-locked host memory allocated by CUDA, not GPU VRAM. Uninitialized.
class PinnedTensor {
public:
    explicit PinnedTensor(std::vector<std::size_t> shape);
    ~PinnedTensor() noexcept;
    PinnedTensor(const PinnedTensor&) = delete;
    PinnedTensor& operator=(const PinnedTensor&) = delete;
    PinnedTensor(PinnedTensor&& other) noexcept;
    PinnedTensor& operator=(PinnedTensor&& other) noexcept;
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] const std::vector<std::size_t>& shape() const noexcept { return shape_; }
    [[nodiscard]] float* data() noexcept { return data_; }
    [[nodiscard]] const float* data() const noexcept { return data_; }
private:
    std::vector<std::size_t> shape_;
    std::size_t size_ = 0;
    float* data_ = nullptr;
};

// Explicit preallocated outputs avoid cudaMalloc/cudaFree on the hot path.
void upload_async(const PinnedTensor& host, DeviceTensor& device, const Stream& stream);
void download_async(const DeviceTensor& device, PinnedTensor& host, const Stream& stream);
void add_async(const DeviceTensor& a, const DeviceTensor& b, DeviceTensor& out, const Stream& stream);
void scale_async(const DeviceTensor& a, float factor, DeviceTensor& out, const Stream& stream);
void matmul_async(const DeviceTensor& a, const DeviceTensor& b, DeviceTensor& out, const Stream& stream);
void matmul_tiled_async(const DeviceTensor& a, const DeviceTensor& b, DeviceTensor& out, const Stream& stream);
}
