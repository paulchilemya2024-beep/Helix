#include "helix/cuda.hpp"
#include "helix/cpu.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

using helix::Tensor;
namespace gpu=helix::gpu;
namespace cpu=helix::cpu;
void same(const Tensor& a,const Tensor& b) {
    if (a.shape()!=b.shape()) throw std::runtime_error("shape mismatch");
    for (std::size_t i=0;i<a.size();++i)
        if (!(std::abs(a.data()[i]-b.data()[i]) <= 1e-4f*(1.0f+std::abs(b.data()[i]))))
            throw std::runtime_error("value mismatch at "+std::to_string(i));
}
int main() {
    if (!gpu::available()) { std::cout<<"SKIP: CUDA device not available\n"; return 77; }
    try {
        std::cout<<"Device: "<<gpu::device_name()<<'\n';
        Tensor a({1027}), b({1027});
        for (std::size_t i=0;i<a.size();++i) {
            a.data()[i]=float(int(i%19)-9)/3; b.data()[i]=float(i%7)/5;
        }
        auto da=gpu::upload(a),db=gpu::upload(b);
        same(gpu::download(da),a);
        std::cout<<"PASS host/device round trip\n";
        same(gpu::download(gpu::add(da,db)),cpu::add(a,b));
        std::cout<<"PASS add with partial CUDA block\n";
        same(gpu::download(gpu::scale(da,-2.5f)),cpu::scale(a,-2.5f));
        std::cout<<"PASS scale\n";
        Tensor x({19,11}),y({11,17});
        for(std::size_t i=0;i<x.size();++i) x.data()[i]=float(int(i%11)-5)/7;
        for(std::size_t i=0;i<y.size();++i) y.data()[i]=float(int(i%13)-6)/9;
        auto dx=gpu::upload(x),dy=gpu::upload(y);
        same(gpu::download(gpu::matmul(dx,dy)),cpu::matmul(x,y));
        std::cout<<"PASS rectangular matrix multiplication\n";
        auto pointer=da.data(); gpu::DeviceTensor moved(std::move(da));
        if(da.size()!=0 || moved.data()!=pointer) throw std::runtime_error("move failed");
        same(gpu::download(moved),a);
        std::cout<<"PASS move-only device ownership\n";
        try { (void)gpu::add(dx,dy); throw std::runtime_error("invalid shape accepted"); }
        catch(const std::invalid_argument&) {}
        try { (void)gpu::download(da); throw std::runtime_error("invalid tensor accepted"); }
        catch(const std::invalid_argument&) {}
        std::cout<<"PASS shape and moved-from validation\n";
        same(gpu::download(gpu::matmul_tiled(dx,dy)),cpu::matmul(x,y));
        std::cout<<"PASS tiled rectangular matrix with edge tiles\n";
        Tensor large_a({33,67}),large_b({67,35});
        for(std::size_t i=0;i<large_a.size();++i) large_a.data()[i]=float(int(i%17)-8)/7;
        for(std::size_t i=0;i<large_b.size();++i) large_b.data()[i]=float(int(i%19)-9)/9;
        auto la=gpu::upload(large_a),lb=gpu::upload(large_b);
        same(gpu::download(gpu::matmul_tiled(la,lb)),cpu::matmul(large_a,large_b));
        std::cout<<"PASS tiled multi-block and multi-K-tile multiplication\n";
        auto one=gpu::upload(Tensor::from_values({1,1},{3}));
        same(gpu::download(gpu::matmul_tiled(one,one)),Tensor::from_values({1,1},{9}));
        try { (void)gpu::matmul_tiled(dx,dx); throw std::runtime_error("invalid tiled shape accepted"); }
        catch(const std::invalid_argument&) {}
        std::cout<<"PASS tiled single element and invalid shape\n9 passed, 0 failed\n";
    } catch(const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
