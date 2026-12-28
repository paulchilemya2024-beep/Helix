#include "helix/cpu.hpp"
#include <stdexcept>

namespace helix::cpu {
namespace {
void require_nonempty(const Tensor& t) {
    if (!t.size()) throw std::invalid_argument("empty tensor");
}
void require_same_shape(const Tensor& a, const Tensor& b) {
    require_nonempty(a);
    require_nonempty(b);
    if (a.shape() != b.shape()) throw std::invalid_argument("tensor shape mismatch");
}
void require_rank(const Tensor& t, std::size_t rank) {
    if (t.rank() != rank) throw std::invalid_argument("wrong tensor rank");
}
}

Tensor add(const Tensor& a, const Tensor& b) {
    require_same_shape(a, b);
    Tensor out(a.shape());
    for (std::size_t i = 0; i < a.size(); ++i)
        out.data()[i] = a.data()[i] + b.data()[i];
    return out;
}
Tensor scale(const Tensor& a, float factor) {
    require_nonempty(a);
    Tensor out(a.shape());
    for (std::size_t i = 0; i < a.size(); ++i)
        out.data()[i] = a.data()[i] * factor;
    return out;
}
float dot(const Tensor& a, const Tensor& b) {
    require_same_shape(a, b);
    require_rank(a, 1);
    float sum = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i)
        sum += a.data()[i] * b.data()[i];
    return sum;
}
Tensor transpose(const Tensor& a) {
    require_rank(a, 2);
    const auto rows = a.shape()[0], cols = a.shape()[1];
    Tensor out({cols, rows});
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t j = 0; j < cols; ++j)
            out.data()[j * rows + i] = a.data()[i * cols + j];
    return out;
}
Tensor matmul(const Tensor& a, const Tensor& b) {
    require_rank(a, 2);
    require_rank(b, 2);
    const auto m = a.shape()[0], k = a.shape()[1], n = b.shape()[1];
    if (k != b.shape()[0]) throw std::invalid_argument("matrix inner dimensions mismatch");
    Tensor out({m, n});
    // Deliberately simple scalar baseline: one dot product per output element.
    const float* x = a.data();
    const float* y = b.data();
    float* z = out.data();
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (std::size_t p = 0; p < k; ++p)
                sum += x[i * k + p] * y[p * n + j];
            z[i * n + j] = sum;
        }
    return out;
}
}
