#pragma once
#include <cstddef>
#include <memory>

namespace helix {

// Owns a contiguous, 64-byte-aligned allocation of float objects.
class Buffer {
public:
    static constexpr std::size_t alignment = 64;
    explicit Buffer(std::size_t count = 0);
    Buffer(const Buffer& other);
    Buffer& operator=(const Buffer& other);
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;
    ~Buffer() = default;

    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] float* data() noexcept { return data_.get(); }
    [[nodiscard]] const float* data() const noexcept { return data_.get(); }
    void swap(Buffer& other) noexcept;

private:
    struct AlignedDelete {
        void operator()(float* pointer) const noexcept;
    };
    std::size_t count_ = 0;
    std::unique_ptr<float[], AlignedDelete> data_;
};
}
