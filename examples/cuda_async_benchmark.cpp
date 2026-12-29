#include "helix/cuda_async.hpp"
#include "helix/cpu.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace gpu=helix::gpu;
namespace cpu=helix::cpu;
using Clock=std::chrono::steady_clock;
using helix::Tensor;
using Kernel=void(*)(const gpu::DeviceTensor&,const gpu::DeviceTensor&,gpu::DeviceTensor&,const gpu::Stream&);
double median(std::vector<double> values) {
    std::sort(values.begin(),values.end()); return values[values.size()/2];
}
void verify(const gpu::PinnedTensor& result,const Tensor& expected) {
    if(result.shape()!=expected.shape()) throw std::runtime_error("shape mismatch");
    for(std::size_t i=0;i<result.size();++i)
        if(!(std::abs(result.data()[i]-expected.data()[i])<=1e-4f*(1+std::abs(expected.data()[i]))))
            throw std::runtime_error("incorrect result");
}
void matrix_tests() {
    const std::pair<const char*,Kernel> kernels[]={{"naive",gpu::matmul_async},{"tiled16",gpu::matmul_tiled_async}};
    std::cout<<"N,method,event_ms,host_submit_wait_ms\n";
    for(std::size_t n:{128u,512u,1024u}) {
        Tensor a({n,n}),b({n,n});
        gpu::PinnedTensor ha(a.shape()),hb(b.shape()),out({n,n});
        gpu::DeviceTensor da(a.shape()),db(b.shape()),dc({n,n});
        for(std::size_t i=0;i<a.size();++i) {
            ha.data()[i]=a.data()[i]=float(int(i%13)-6)/13;
            hb.data()[i]=b.data()[i]=float(int(i%7)-3)/7;
        }
        auto expected=cpu::matmul_cached(a,b);
        gpu::Stream stream;
        gpu::Event start,stop;
        gpu::upload_async(ha,da,stream); gpu::upload_async(hb,db,stream); stream.synchronize();
        for(const auto& [name,run]:kernels) {
            run(da,db,dc,stream); stream.synchronize();
            std::vector<double> event_ms,host_ms;
            for(int rep=0;rep<5;++rep) {
                // GPU events are queued before/after the preallocated kernel.
                auto before=Clock::now();
                start.record(stream); run(da,db,dc,stream); stop.record(stream); stop.synchronize();
                auto after=Clock::now();
                event_ms.push_back(gpu::Event::elapsed_ms(start,stop));
                host_ms.push_back(std::chrono::duration<double,std::milli>(after-before).count());
                gpu::download_async(dc,out,stream); stream.synchronize(); verify(out,expected);
            }
            std::cout<<n<<','<<name<<','<<median(event_ms)<<','<<median(host_ms)<<'\n';
        }
    }
}
struct Job {
    gpu::PinnedTensor input,output;
    gpu::DeviceTensor x,y;
    explicit Job(std::size_t n):input({n}),output({n}),x({n}),y({n}) {}
    void enqueue(const gpu::Stream& s) {
        gpu::upload_async(input,x,s);
        gpu::scale_async(x,2.0f,y,s);
        gpu::download_async(y,output,s);
    }
    void validate() const {
        for(std::size_t i=0;i<input.size();++i)
            if(output.data()[i]!=2.0f*input.data()[i]) throw std::runtime_error("pipeline mismatch");
    }
};
void pipeline() {
    constexpr std::size_t n=1048579;
    constexpr int jobs=4;
    // Each job owns independent pinned and device buffers; allocation excluded.
    std::vector<Job> work; work.reserve(jobs);
    for(int j=0;j<jobs;++j) {
        work.emplace_back(n);
        for(std::size_t i=0;i<n;++i) work.back().input.data()[i]=float(int(i%19)-9+j);
    }
    gpu::Stream s0,s1;
    auto run=[&](bool dual) {
        auto start=Clock::now();
        for(int j=0;j<jobs;++j) work[j].enqueue(dual && j%2 ? s1:s0);
        s0.synchronize(); if(dual) s1.synchronize();
        auto stop=Clock::now();
        for(const auto& job:work) job.validate();
        return std::chrono::duration<double,std::milli>(stop-start).count();
    };
    (void)run(false); (void)run(true);
    std::vector<double> single,dual;
    for(int rep=0;rep<5;++rep) {
        // Alternate ordering to reduce systematic warm-up and clock effects.
        if(rep%2) { dual.push_back(run(true)); single.push_back(run(false)); }
        else { single.push_back(run(false)); dual.push_back(run(true)); }
    }
    std::cout<<"jobs,elements_per_job,streams,batch_wall_ms\n";
    std::cout<<jobs<<','<<n<<",1,"<<median(single)<<'\n';
    std::cout<<jobs<<','<<n<<",2,"<<median(dual)<<'\n';
}
int main() {
    if(!gpu::available()) { std::cout<<"SKIP: no CUDA device\n"; return 77; }
    try {
        std::cout<<std::fixed<<std::setprecision(4)<<"Device: "<<gpu::device_name()<<'\n';
        int device=0; cudaDeviceProp prop{};
        if(cudaGetDevice(&device)==cudaSuccess && cudaGetDeviceProperties(&prop,device)==cudaSuccess)
            std::cout<<"asyncEngineCount="<<prop.asyncEngineCount<<", concurrentKernels="<<prop.concurrentKernels<<'\n';
        matrix_tests(); pipeline();
    } catch(const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
