#include "helix/tensor.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace helix {
namespace {
std::vector<std::size_t> make_strides(const std::vector<std::size_t>& shape) {
    if (shape.empty()) throw std::invalid_argument("shape must have positive rank");
    std::vector<std::size_t> strides(shape.size());
    std::size_t product = 1;
    for (std::size_t i = shape.size(); i-- > 0;) {
        if (shape[i] == 0) throw std::invalid_argument("zero extents are not supported");
        strides[i] = product;
        if (shape[i] > std::numeric_limits<std::size_t>::max() / product)
            throw std::length_error("tensor element count overflows");
        product *= shape[i];
    }
    return strides;
}
}

Tensor::Tensor(std::vector<std::size_t> shape)
    : shape_(std::move(shape)), strides_(make_strides(shape_)),
      buffer_(shape_.front() * strides_.front()) {}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        Tensor replacement(other);
        swap(replacement);
    }
    return *this;
}
Tensor::Tensor(Tensor&& other) noexcept
    : shape_(std::move(other.shape_)), strides_(std::move(other.strides_)),
      buffer_(std::move(other.buffer_)) {
    other.shape_.clear();
    other.strides_.clear();
}
Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        Tensor replacement(std::move(other));
        swap(replacement);
    }
    return *this;
}
void Tensor::swap(Tensor& other) noexcept {
    shape_.swap(other.shape_);
    strides_.swap(other.strides_);
    buffer_.swap(other.buffer_);
}

Tensor Tensor::from_values(std::vector<std::size_t> shape, std::initializer_list<float> values) {
    Tensor tensor(std::move(shape));
    if (values.size() != tensor.size()) throw std::invalid_argument("wrong number of values");
    std::copy(values.begin(), values.end(), tensor.data());
    return tensor;
}

std::size_t Tensor::offset(std::initializer_list<std::size_t> indices) const {
    if (!size() || indices.size() != rank()) throw std::invalid_argument("wrong index rank or empty tensor");
    std::size_t result = 0;
    std::size_t axis = 0;
    for (auto index : indices) {
        if (index >= shape_[axis]) throw std::out_of_range("tensor index out of range");
        result += index * strides_[axis];
        ++axis;
    }
    return result;
}
float& Tensor::at(std::initializer_list<std::size_t> indices) { return data()[offset(indices)]; }
const float& Tensor::at(std::initializer_list<std::size_t> indices) const { return data()[offset(indices)]; }

void Tensor::reshape(std::vector<std::size_t> shape) {
    auto strides = make_strides(shape);
    if (shape.front() * strides.front() != size())
        throw std::invalid_argument("reshape must preserve the element count");
    shape_.swap(shape);
    strides_.swap(strides);
}
}
