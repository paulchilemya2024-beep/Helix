#include "helix/buffer.hpp"
#include <algorithm>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

namespace helix {

void Buffer::AlignedDelete::operator()(float* pointer) const noexcept {
    // float has a trivial destructor. Match the aligned allocation exactly.
    ::operator delete[](pointer, std::align_val_t{Buffer::alignment});
}

Buffer::Buffer(std::size_t count) : count_(count) {
    if (count == 0) return;
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::length_error("buffer byte size overflows");

    // Allocate raw storage, then start the lifetime of zero-initialized floats.
    data_.reset(static_cast<float*>(
        ::operator new[](count * sizeof(float), std::align_val_t{alignment})));
    std::uninitialized_value_construct_n(data(), count);
}

Buffer::Buffer(const Buffer& other) : Buffer(other.size()) {
    if (count_) std::copy_n(other.data(), count_, data());
}

Buffer& Buffer::operator=(const Buffer& other) {
    if (this != &other) {
        Buffer replacement(other);
        swap(replacement);
    }
    return *this;
}

Buffer::Buffer(Buffer&& other) noexcept
    : count_(std::exchange(other.count_, 0)), data_(std::move(other.data_)) {}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        data_ = std::move(other.data_);
        count_ = std::exchange(other.count_, 0);
    }
    return *this;
}

void Buffer::swap(Buffer& other) noexcept {
    std::swap(count_, other.count_);
    data_.swap(other.data_);
}
}
