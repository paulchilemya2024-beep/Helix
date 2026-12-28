#include "helix/cpu.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    using clock = std::chrono::steady_clock;
    constexpr int repetitions = 5;
    std::cout << "Baseline CPU matmul (median of 5, includes output allocation)\n";
    std::cout << "N,median_ms,estimated_GFLOPS,checksum\n";
    for (std::size_t n : {64u, 128u, 256u, 512u}) {
        helix::Tensor a({n, n}), b({n, n});
        for (std::size_t i = 0; i < a.size(); ++i) {
            a.data()[i] = float(i % 13) / 13.0f;
            b.data()[i] = float(i % 7) / 7.0f;
        }
        auto warmup = helix::cpu::matmul(a, b);
        double checksum = warmup.data()[0];
        std::vector<double> times;
        for (int repeat = 0; repeat < repetitions; ++repeat) {
            auto start = clock::now();
            auto output = helix::cpu::matmul(a, b);
            auto stop = clock::now();
            times.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
            for (std::size_t i = 0; i < output.size(); ++i) checksum += output.data()[i];
        }
        std::sort(times.begin(), times.end());
        double ms = times[repetitions / 2];
        double gflops = 2.0 * n * n * n / (ms * 1e6);
        std::cout << n << ',' << std::fixed << std::setprecision(3)
                  << ms << ',' << gflops << ',' << checksum << '\n';
    }
}
