#include "helix/cpu.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    using clock = std::chrono::steady_clock;
    constexpr int repetitions = 5;
    std::cout << "CPU matmul (median of 5, includes output allocation and thread creation)\n";
    std::cout << "Explicit x86 SIMD available: " << helix::cpu::simd_available() << "\n";
    std::cout << "N,method,median_ms,estimated_GFLOPS,checksum\n";
    using Fn = helix::Tensor(*)(const helix::Tensor&, const helix::Tensor&);
    const std::pair<const char*,Fn> methods[] = {
        {"baseline",helix::cpu::matmul},
        {"cached",helix::cpu::matmul_cached},
        {"simd",helix::cpu::matmul_simd},
        {"parallel4",+[](const helix::Tensor& a,const helix::Tensor& b) {
            return helix::cpu::matmul_parallel(a,b,4);
        }}
    };
    for (std::size_t n : {64u, 128u, 256u, 512u}) {
        helix::Tensor a({n, n}), b({n, n});
        for (std::size_t i = 0; i < a.size(); ++i) {
            a.data()[i] = float(i % 13) / 13.0f;
            b.data()[i] = float(i % 7) / 7.0f;
        }
        for (const auto& [name, run] : methods) {
        auto warmup = run(a, b);
        double checksum = warmup.data()[0];
        std::vector<double> times;
        for (int repeat = 0; repeat < repetitions; ++repeat) {
            auto start = clock::now();
            auto output = run(a, b);
            auto stop = clock::now();
            times.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
            for (std::size_t i = 0; i < output.size(); ++i) checksum += output.data()[i];
        }
        std::sort(times.begin(), times.end());
        double ms = times[repetitions / 2];
        double gflops = 2.0 * n * n * n / (ms * 1e6);
        std::cout << n << ',' << name << ',' << std::fixed << std::setprecision(3)
                  << ms << ',' << gflops << ',' << checksum << '\n';
        }
    }
}
