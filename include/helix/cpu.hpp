#pragma once
#include "helix/tensor.hpp"

namespace helix::cpu {
[[nodiscard]] Tensor add(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor scale(const Tensor& a, float factor);
[[nodiscard]] float dot(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor transpose(const Tensor& a);
[[nodiscard]] Tensor matmul(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor matmul_cached(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor matmul_simd(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor matmul_parallel(const Tensor& a, const Tensor& b, std::size_t workers = 0);
[[nodiscard]] bool simd_available() noexcept;
}
