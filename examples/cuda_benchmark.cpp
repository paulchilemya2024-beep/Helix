#include "helix/cuda.hpp"
#include "helix/cpu.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using helix::Tensor;
namespace gpu=helix::gpu;
namespace cpu=helix::cpu;
using Clock=std::chrono::steady_clock;
using Fn=gpu::DeviceTensor(*)(const gpu::DeviceTensor&,const gpu::DeviceTensor&);

double median(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    return v[v.size()/2];
}
void verify(const Tensor& actual,const Tensor& expected) {
    if(actual.shape()!=expected.shape()) throw std::runtime_error("shape mismatch");
    for(std::size_t i=0;i<actual.size();++i)
        if(!(std::abs(actual.data()[i]-expected.data()[i])<=1e-4f*(1+std::abs(expected.data()[i]))))
            throw std::runtime_error("GPU benchmark result mismatch");
}
int main() {
    if(!gpu::available()) { std::cerr<<"No CUDA device\n"; return 77; }
    try {
        std::cout<<"Device: "<<gpu::device_name()<<"\n";
        std::cout<<"N,method,resident_ms,end_to_end_ms,checksum\n";
        const std::pair<const char*,Fn> methods[]={{"naive",gpu::matmul},{"tiled16",gpu::matmul_tiled}};
        for(std::size_t n : {64u,128u,256u,512u,1024u}) {
            Tensor a({n,n}), b({n,n});
            for(std::size_t i=0;i<a.size();++i) {
                a.data()[i]=float(int(i%13)-6)/13;
                b.data()[i]=float(int(i%7)-3)/7;
            }
            auto da=gpu::upload(a),db=gpu::upload(b);
            auto expected=cpu::matmul_cached(a,b);
            for(const auto& [name,run] : methods) {
                verify(gpu::download(run(da,db)),expected);
                std::vector<double> resident,end;
                double checksum=0;
                for(int rep=0;rep<5;++rep) {
                    auto start=Clock::now();
                    auto dc=run(da,db);
                    auto stop=Clock::now();
                    resident.push_back(std::chrono::duration<double,std::milli>(stop-start).count());
                    auto result=gpu::download(dc);
                    verify(result,expected);
                    start=Clock::now();
                    auto ta=gpu::upload(a),tb=gpu::upload(b);
                    auto tc=run(ta,tb);
                    auto host=gpu::download(tc);
                    stop=Clock::now();
                    end.push_back(std::chrono::duration<double,std::milli>(stop-start).count());
                    verify(host,expected);
                    for(std::size_t i=0;i<host.size();++i) checksum+=host.data()[i];
                }
                std::cout<<n<<','<<name<<','<<std::fixed<<std::setprecision(3)
                         <<median(resident)<<','<<median(end)<<','<<checksum<<'\n';
            }
        }
    } catch(const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
