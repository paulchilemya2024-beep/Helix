#include "helix/cpu.hpp"
#include <cstdint>
#include <iostream>

int main() {
    auto a = helix::Tensor::from_values({2, 3}, {1, 2, 3, 4, 5, 6});
    auto b = helix::Tensor::from_values({3, 2}, {7, 8, 9, 10, 11, 12});
    std::cout << "Helix v0.3 | row-major storage\n";
    for (std::size_t i = 0; i < a.size(); ++i)
        std::cout << "element " << i << ": " << a.data()[i] << " at "
                  << static_cast<const void*>(a.data() + i) << '\n';
    std::cout << "sizeof(float): " << sizeof(float)
              << " bytes; base address mod 64: "
              << reinterpret_cast<std::uintptr_t>(a.data()) % 64 << "\n";
    auto c = helix::cpu::matmul(a, b);
    std::cout << "A x B:\n";
    for (std::size_t i = 0; i < c.shape()[0]; ++i) {
        for (std::size_t j = 0; j < c.shape()[1]; ++j) std::cout << c.at({i, j}) << ' ';
        std::cout << '\n';
    }
}
