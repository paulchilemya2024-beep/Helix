#include "helix/cpu.hpp"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {
int passed = 0, failed = 0;
void check(bool condition) {
    if (!condition) throw std::runtime_error("assertion failed");
}
template<class E, class F> void throws(F&& action) {
    try { action(); }
    catch (const E&) { return; }
    throw std::runtime_error("expected exception");
}
template<class F> void test(const char* name, F action) {
    try { action(); ++passed; std::cout << "PASS " << name << '\n'; }
    catch (const std::exception& e) {
        ++failed; std::cerr << "FAIL " << name << ": " << e.what() << '\n';
    }
}
using helix::Buffer;
using helix::Tensor;
namespace cpu = helix::cpu;
}
int main() {
    test("v1: aligned, zero-initialized memory", [] {
        Buffer b(37);
        check(reinterpret_cast<std::uintptr_t>(b.data()) % Buffer::alignment == 0);
        for (std::size_t i = 0; i < b.size(); ++i) check(b.data()[i] == 0.0f);
        check(Buffer{}.data() == nullptr);
    });
    test("v1: ownership and copy/move assignment", [] {
        Buffer a(2); a.data()[0] = 17;
        Buffer b(a); check(b.data() != a.data() && b.data()[0] == 17);
        b.data()[0] = 8; check(a.data()[0] == 17);
        auto* address = a.data();
        Buffer c(std::move(a)); check(c.data() == address && a.size() == 0 && !a.data());
        b = c; check(b.data() != c.data() && b.data()[0] == 17);
        b = std::move(c); check(b.data() == address && c.size() == 0);
    });
    test("v1: reject allocation overflow", [] {
        throws<std::length_error>([] { Buffer b(std::numeric_limits<std::size_t>::max()); });
        throws<std::length_error>([] { Tensor t({std::numeric_limits<std::size_t>::max(), 2}); });
    });
    test("v1: 3D row-major strides and address", [] {
        Tensor t({2, 3, 4});
        check(t.strides() == std::vector<std::size_t>{12, 4, 1});
        check(t.offset({1, 2, 3}) == 23);
        t.at({1, 2, 3}) = 42;
        check(&t.at({1, 2, 3}) == t.data() + 23 && t.data()[23] == 42);
    });
    test("v1: shape and index validation", [] {
        throws<std::invalid_argument>([] { Tensor t({}); });
        throws<std::invalid_argument>([] { Tensor t({2, 0}); });
        auto t = Tensor::from_values({2}, {1, 2});
        throws<std::out_of_range>([&] { (void)t.at({2}); });
        throws<std::invalid_argument>([&] { (void)t.at({0, 1}); });
        throws<std::invalid_argument>([] { (void)Tensor::from_values({2}, {1}); });
    });
    test("v1: reshape preserves storage and values", [] {
        auto t = Tensor::from_values({2, 3}, {1, 2, 3, 4, 5, 6});
        auto* p = t.data(); t.reshape({3, 2});
        check(t.data() == p && t.at({2, 1}) == 6);
        throws<std::invalid_argument>([&] { t.reshape({7}); });
        check(t.shape() == std::vector<std::size_t>{3, 2});
    });
    test("v1: Tensor deep copy and safe moves", [] {
        auto a = Tensor::from_values({1}, {9});
        Tensor b({2}); b = a;
        b.at({0}) = 4; check(a.at({0}) == 9);
        auto* p = a.data(); Tensor c(std::move(a));
        check(c.data() == p && a.size() == 0 && a.rank() == 0);
        b = std::move(c); check(b.data() == p && c.rank() == 0);
        throws<std::invalid_argument>([&] { (void)c.at({}); });
    });
    test("v2: elementwise add and scale", [] {
        auto a = Tensor::from_values({2, 2}, {1, -2, 3, 4});
        auto b = Tensor::from_values({2, 2}, {5, 6, -3, 1});
        auto c = cpu::add(a, b); auto d = cpu::scale(c, 0.5f);
        check(c.at({0, 0}) == 6 && c.at({0, 1}) == 4 && c.at({1, 0}) == 0 && c.at({1, 1}) == 5);
        check(d.at({0, 0}) == 3 && d.at({1, 1}) == 2.5f && a.at({0, 0}) == 1);
    });
    test("v2: vector dot", [] {
        auto a = Tensor::from_values({3}, {1, 2, 3});
        auto b = Tensor::from_values({3}, {4, 5, 6});
        check(cpu::dot(a, b) == 32);
    });
    test("v2: rectangular transpose", [] {
        auto a = Tensor::from_values({2, 3}, {1, 2, 3, 4, 5, 6});
        auto b = cpu::transpose(a);
        check(b.shape() == std::vector<std::size_t>{3, 2});
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j = 0; j < 3; ++j) check(a.at({i,j}) == b.at({j,i}));
    });
    test("v2: rectangular matrix multiplication", [] {
        auto a = Tensor::from_values({2, 3}, {1, 2, 3, 4, 5, 6});
        auto b = Tensor::from_values({3, 2}, {7, 8, 9, 10, 11, 12});
        auto c = cpu::matmul(a, b);
        check(c.shape() == std::vector<std::size_t>{2, 2});
        check(c.at({0,0}) == 58 && c.at({0,1}) == 64 && c.at({1,0}) == 139 && c.at({1,1}) == 154);
    });
    test("v2: matrices with one-element inner dimension", [] {
        auto a = Tensor::from_values({2, 1}, {-2, 3});
        auto b = Tensor::from_values({1, 3}, {4, -1, 2});
        auto c = cpu::matmul(a, b);
        check(c.at({0,0}) == -8 && c.at({0,1}) == 2 && c.at({0,2}) == -4);
        check(c.at({1,0}) == 12 && c.at({1,1}) == -3 && c.at({1,2}) == 6);
    });
    test("v2: incompatible shapes and ranks", [] {
        Tensor a({2, 3}), b({2, 2}), v({2});
        throws<std::invalid_argument>([&] { (void)cpu::add(a, b); });
        throws<std::invalid_argument>([&] { (void)cpu::matmul(a, b); });
        throws<std::invalid_argument>([&] { (void)cpu::matmul(a, v); });
        throws<std::invalid_argument>([&] { (void)cpu::dot(a, a); });
        throws<std::invalid_argument>([&] { (void)cpu::transpose(v); });
    });
    test("v3: optimized variants match rectangular scalar reference", [] {
        Tensor a({13,9}), b({9,7});
        for (std::size_t i=0;i<a.size();++i) a.data()[i]=float(int(i%11)-5)/7;
        for (std::size_t i=0;i<b.size();++i) b.data()[i]=float(int(i%13)-6)/9;
        auto expected=cpu::matmul(a,b);
        for (auto actual : {cpu::matmul_cached(a,b),cpu::matmul_simd(a,b),
                            cpu::matmul_parallel(a,b,4),cpu::matmul_parallel(a,b,99)}) {
            check(actual.shape()==expected.shape());
            for (std::size_t i=0;i<actual.size();++i)
                check(std::abs(actual.data()[i]-expected.data()[i]) < 1e-5f);
        }
    });
    test("v3: SIMD tails and single-row worker partition", [] {
        auto a=Tensor::from_values({1,2},{3,-1});
        auto b=Tensor::from_values({2,3},{1,2,3,4,5,6});
        auto c=cpu::matmul_parallel(a,b,8);
        check(c.at({0,0})==-1 && c.at({0,1})==1 && c.at({0,2})==3);
    });
    test("v3: reject incompatible matrix shapes", [] {
        Tensor a({2,3}), b({2,2});
        throws<std::invalid_argument>([&] { (void)cpu::matmul_cached(a,b); });
        throws<std::invalid_argument>([&] { (void)cpu::matmul_simd(a,b); });
        throws<std::invalid_argument>([&] { (void)cpu::matmul_parallel(a,b); });
    });
    std::cout << passed << " passed, " << failed << " failed\n";
    return failed != 0;
}
