#pragma once
#include "helix/buffer.hpp"
#include <initializer_list>
#include <vector>

namespace helix {

// Dense row-major tensor. Shape and strides are measured in elements.
class Tensor {
public:
    explicit Tensor(std::vector<std::size_t> shape);
    Tensor(const Tensor&) = default;
    Tensor& operator=(const Tensor& other);
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;
    static Tensor from_values(std::vector<std::size_t> shape,
                              std::initializer_list<float> values);

    [[nodiscard]] std::size_t size() const noexcept { return buffer_.size(); }
    [[nodiscard]] std::size_t rank() const noexcept { return shape_.size(); }
    [[nodiscard]] const std::vector<std::size_t>& shape() const noexcept { return shape_; }
    [[nodiscard]] const std::vector<std::size_t>& strides() const noexcept { return strides_; }
    [[nodiscard]] float* data() noexcept { return buffer_.data(); }
    [[nodiscard]] const float* data() const noexcept { return buffer_.data(); }

    [[nodiscard]] std::size_t offset(std::initializer_list<std::size_t> indices) const;
    float& at(std::initializer_list<std::size_t> indices);
    const float& at(std::initializer_list<std::size_t> indices) const;
    void reshape(std::vector<std::size_t> shape);
    void swap(Tensor& other) noexcept;

private:
    std::vector<std::size_t> shape_;
    std::vector<std::size_t> strides_;
    Buffer buffer_;
};
}
