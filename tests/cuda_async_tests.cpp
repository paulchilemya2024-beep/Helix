#include "helix/cuda_async.hpp"
#include "helix/cpu.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace gpu=helix::gpu;
namespace cpu=helix::cpu;
using helix::Tensor;
void check(bool condition) { if(!condition) throw std::runtime_error("assertion failed"); }
template<class F> void invalid(F f) {
    try { f(); } catch(const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid input accepted");
}
void same(const gpu::PinnedTensor& actual,const Tensor& expected) {
    check(actual.shape()==expected.shape());
    for(std::size_t i=0;i<actual.size();++i)
        check(std::abs(actual.data()[i]-expected.data()[i])<=1e-4f*(1+std::abs(expected.data()[i])));
}
int main() {
    if(!gpu::available()) { std::cout<<"SKIP: no CUDA device\n"; return 77; }
    try {
        static_assert(!std::is_copy_constructible_v<gpu::PinnedTensor>);
        static_assert(!std::is_copy_constructible_v<gpu::Stream>);
        static_assert(!std::is_copy_constructible_v<gpu::Event>);
        std::cout<<"Device: "<<gpu::device_name()<<'\n';
        gpu::PinnedTensor a({1027}),b({1027}),out({1027});
        Tensor ca({1027}),cb({1027});
        for(std::size_t i=0;i<a.size();++i) {
            a.data()[i]=ca.data()[i]=float(int(i%17)-8);
            b.data()[i]=cb.data()[i]=float(i%9);
        }
        auto* addr=a.data(); gpu::PinnedTensor moved(std::move(a));
        check(moved.data()==addr && a.size()==0 && a.data()==nullptr);
        a=std::move(moved); check(a.data()==addr && moved.size()==0);
        std::cout<<"PASS pinned move-only ownership\n";
        gpu::DeviceTensor da({1027}),db({1027}),dc({1027}),dd({1027});
        gpu::PinnedTensor wrong({2});
        gpu::Stream first,second;
        gpu::Event begin,end,uploaded;
        gpu::upload_async(a,da,first);
        gpu::download_async(da,out,first);
        first.synchronize(); same(out,ca);
        std::cout<<"PASS asynchronous partial-block round trip\n";
        gpu::upload_async(b,db,first);
        gpu::add_async(da,db,dc,first);
        gpu::scale_async(dc,2.0f,dd,first);
        gpu::download_async(dd,out,first);
        first.synchronize(); same(out,cpu::scale(cpu::add(ca,cb),2));
        std::cout<<"PASS FIFO upload-add-scale-download in one stream\n";
        gpu::upload_async(a,da,first);
        uploaded.record(first);
        second.wait(uploaded);
        gpu::scale_async(da,-3.0f,dc,second);
        gpu::download_async(dc,out,second);
        end.record(second); end.synchronize();
        check(end.ready()); same(out,cpu::scale(ca,-3));
        first.synchronize();
        std::cout<<"PASS cross-stream event dependency and completion\n";
        begin.record(first);
        gpu::add_async(da,db,dc,first);
        end.record(first); end.synchronize();
        check(std::isfinite(gpu::Event::elapsed_ms(begin,end)) && gpu::Event::elapsed_ms(begin,end)>=0);
        std::cout<<"PASS CUDA event timing\n";
        invalid([&]{gpu::upload_async(wrong,da,first);});
        invalid([&]{gpu::add_async(da,db,da,first);});
        invalid([&]{gpu::download_async(da,moved,first);});
        gpu::Event never;
        invalid([&]{second.wait(never);});
        invalid([&]{(void)never.ready();});
        std::cout<<"PASS invalid copy, alias and unrecorded event rejection\n";
        {
            Tensor x({19,33}),y({33,21});
            gpu::PinnedTensor hx(x.shape()),hy(y.shape()),hz({19,21});
            gpu::DeviceTensor dx(x.shape()),dy(y.shape()),dz({19,21});
            for(std::size_t i=0;i<x.size();++i) hx.data()[i]=x.data()[i]=float(int(i%11)-5)/7;
            for(std::size_t i=0;i<y.size();++i) hy.data()[i]=y.data()[i]=float(int(i%13)-6)/9;
            gpu::Stream s;
            gpu::upload_async(hx,dx,s); gpu::upload_async(hy,dy,s);
            gpu::matmul_async(dx,dy,dz,s); gpu::download_async(dz,hz,s);
            s.synchronize(); same(hz,cpu::matmul(x,y));
            gpu::matmul_tiled_async(dx,dy,dz,s); gpu::download_async(dz,hz,s);
            s.synchronize(); same(hz,cpu::matmul(x,y));
            invalid([&]{gpu::matmul_tiled_async(dx,dy,dx,s);});
        }
        std::cout<<"PASS naive and tiled async rectangular matmul\n";
        std::cout<<"7 passed, 0 failed\n";
    } catch(const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
