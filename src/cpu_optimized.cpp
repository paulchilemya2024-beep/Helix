#include "helix/cpu.hpp"
#include <algorithm>
#include <stdexcept>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#define HELIX_SSE 1
#else
#define HELIX_SSE 0
#endif

namespace helix::cpu {
namespace {
struct Dimensions { std::size_t m, k, n; };
Dimensions dimensions(const Tensor& a, const Tensor& b) {
    if (a.rank() != 2 || b.rank() != 2 || a.shape()[1] != b.shape()[0])
        throw std::invalid_argument("matrix shapes are incompatible");
    return {a.shape()[0], a.shape()[1], b.shape()[1]};
}

// Each worker owns a disjoint range of output rows. Input rows are immutable.
void rows(const float* a, const float* b, float* c, Dimensions d,
          std::size_t first, std::size_t last, bool vectorize) noexcept {
    for (std::size_t i = first; i < last; ++i) {
        float* dst = c + i*d.n;
        for (std::size_t p = 0; p < d.k; ++p) {
            const float x = a[i*d.k+p];
            const float* src = b + p*d.n;
            std::size_t j = 0;
#if HELIX_SSE
            if (vectorize) {
                const __m128 broadcast = _mm_set1_ps(x);
                for (; d.n-j >= 4; j += 4) {
                    const __m128 old = _mm_loadu_ps(dst+j);
                    const __m128 input = _mm_loadu_ps(src+j);
                    _mm_storeu_ps(dst+j, _mm_add_ps(old, _mm_mul_ps(broadcast, input)));
                }
            }
#else
            (void)vectorize;
#endif
            // Handles columns remaining after the SIMD loop (or all columns).
            for (; j < d.n; ++j) dst[j] += x*src[j];
        }
    }
}
}

bool simd_available() noexcept { return HELIX_SSE != 0; }

Tensor matmul_cached(const Tensor& a, const Tensor& b) {
    auto d = dimensions(a,b);
    Tensor out({d.m,d.n});
    rows(a.data(),b.data(),out.data(),d,0,d.m,false);
    return out;
}

Tensor matmul_simd(const Tensor& a, const Tensor& b) {
    auto d = dimensions(a,b);
    Tensor out({d.m,d.n});
    rows(a.data(),b.data(),out.data(),d,0,d.m,true);
    return out;
}

Tensor matmul_parallel(const Tensor& a, const Tensor& b, std::size_t workers) {
    auto d = dimensions(a,b);
    Tensor out({d.m,d.n});
    if (workers == 0) workers = std::max(1u,std::thread::hardware_concurrency());
    workers = std::min({workers,d.m,std::size_t{32}});
    if (workers == 1) {
        rows(a.data(),b.data(),out.data(),d,0,d.m,true);
        return out;
    }
    {
        std::vector<std::jthread> pool;
        pool.reserve(workers);
        std::size_t first = 0;
        for (std::size_t w = 0; w < workers; ++w) {
            const auto last = first + d.m/workers + (w < d.m%workers ? 1 : 0);
            pool.emplace_back([&,first,last] { rows(a.data(),b.data(),out.data(),d,first,last,true); });
            first = last;
        }
        // jthread destructors join before output is returned.
    }
    return out;
}
}
