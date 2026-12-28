#pragma once
#include "helix/tensor.hpp"
#include <string>

namespace helix::gpu {
// Move-only ownership of dense float device memory. Single current CUDA device.
// Raw constructor leaves values uninitialized: fill via upload or a CUDA kernel.
// Operations are synchronous in v0.4. No implicit CPU fallback.
class DeviceTensor {
public:
    explicit DeviceTensor(std::vector<std::size_t> shape);
    ~DeviceTensor() noexcept;
    DeviceTensor(const DeviceTensor&) = delete;
    DeviceTensor& operator=(const DeviceTensor&) = delete;
    DeviceTensor(DeviceTensor&& other) noexcept;
    DeviceTensor& operator=(DeviceTensor&& other) noexcept;
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] const std::vector<std::size_t>& shape() const noexcept { return shape_; }
    // Device pointer: pass to CUDA kernels, never dereference on the CPU.
    [[nodiscard]] float* data() noexcept { return data_; }
    [[nodiscard]] const float* data() const noexcept { return data_; }
private:
    std::vector<std::size_t> shape_;
    std::size_t size_ = 0;
    float* data_ = nullptr;
};
[[nodiscard]] bool available() noexcept;
[[nodiscard]] std::string device_name();
[[nodiscard]] DeviceTensor upload(const Tensor& host);
[[nodiscard]] Tensor download(const DeviceTensor& device);
[[nodiscard]] DeviceTensor add(const DeviceTensor& a, const DeviceTensor& b);
[[nodiscard]] DeviceTensor scale(const DeviceTensor& a, float factor);
[[nodiscard]] DeviceTensor matmul(const DeviceTensor& a, const DeviceTensor& b);
[[nodiscard]] DeviceTensor matmul_tiled(const DeviceTensor& a, const DeviceTensor& b);
}
