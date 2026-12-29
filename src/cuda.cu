#include "helix/cuda.hpp"
#include "helix/cuda_async.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace helix::gpu {
namespace {
void checked(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(result));
}
std::size_t count(const std::vector<std::size_t>& shape) {
    if (shape.empty()) throw std::invalid_argument("empty tensor shape");
    std::size_t n = 1;
    for (auto extent : shape) {
        if (!extent) throw std::invalid_argument("zero tensor extent");
        if (extent > std::numeric_limits<std::size_t>::max()/n)
            throw std::length_error("tensor size overflow");
        n *= extent;
    }
    if (n > std::numeric_limits<std::size_t>::max()/sizeof(float))
        throw std::length_error("tensor byte size overflow");
    return n;
}
constexpr unsigned threads = 256;
unsigned blocks(std::size_t n) {
    return static_cast<unsigned>(std::min(std::size_t{65535}, (n-1)/threads+1));
}
void finish() {
    checked(cudaGetLastError(),"kernel launch");
    checked(cudaDeviceSynchronize(),"kernel execution");
}
void require_valid(const DeviceTensor& t) {
    if (!t.size()) throw std::invalid_argument("empty device tensor");
}
__global__ void add_kernel(const float* a,const float* b,float* c,std::size_t n) {
    for (std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
         i<n; i+=std::size_t(gridDim.x)*blockDim.x)
        c[i]=a[i]+b[i];
}
__global__ void scale_kernel(const float* a,float* c,float factor,std::size_t n) {
    for (std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
         i<n; i+=std::size_t(gridDim.x)*blockDim.x)
        c[i]=a[i]*factor;
}
__global__ void matmul_kernel(const float* a,const float* b,float* c,
                              std::size_t m,std::size_t k,std::size_t n) {
    // Flatten MxN output: adjacent threads work on adjacent output columns.
    for (std::size_t index=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
         index<m*n; index+=std::size_t(gridDim.x)*blockDim.x) {
        const std::size_t i=index/n, j=index%n;
        float sum=0.0f;
        for (std::size_t p=0;p<k;++p) sum+=a[i*k+p]*b[p*n+j];
        c[index]=sum;
    }
}

// A 16x16 block computes a 16x16 output tile. Each input tile is staged
// in shared memory so 256 threads can reuse it rather than reload from VRAM.
constexpr unsigned tile = 16;
__global__ void matmul_tiled_kernel(const float* a,const float* b,float* c,
                                    std::size_t m,std::size_t k,std::size_t n) {
    __shared__ float left[tile][tile];
    __shared__ float right[tile][tile];
    const unsigned x=threadIdx.x, y=threadIdx.y;
    const std::size_t tile_cols=(n-1)/tile+1, tile_rows=(m-1)/tile+1;
    for (std::size_t id=blockIdx.x; id<tile_rows*tile_cols; id+=gridDim.x) {
        const std::size_t row=(id/tile_cols)*tile+y;
        const std::size_t col=(id%tile_cols)*tile+x;
        float sum=0.0f;
        for (std::size_t base=0;base<k;base+=tile) {
            const auto ac=base+x, br=base+y;
            left[y][x]=(row<m && ac<k) ? a[row*k+ac] : 0.0f;
            right[y][x]=(br<k && col<n) ? b[br*n+col] : 0.0f;
            __syncthreads();
            for(unsigned p=0;p<tile;++p) sum+=left[y][p]*right[p][x];
            __syncthreads();
        }
        if(row<m && col<n) c[row*n+col]=sum;
    }
}
}
bool available() noexcept {
    int devices=0;
    return cudaGetDeviceCount(&devices)==cudaSuccess && devices>0;
}
std::string device_name() {
    int device=0;
    checked(cudaGetDevice(&device),"cudaGetDevice");
    cudaDeviceProp prop{};
    checked(cudaGetDeviceProperties(&prop,device),"cudaGetDeviceProperties");
    return prop.name;
}
DeviceTensor::DeviceTensor(std::vector<std::size_t> shape)
    : shape_(std::move(shape)), size_(count(shape_)) {
    checked(cudaMalloc(reinterpret_cast<void**>(&data_),size_*sizeof(float)),"cudaMalloc");
    // Device storage is not initialized; upload or a kernel fills it before use.
}
DeviceTensor::~DeviceTensor() noexcept {
    if (data_) (void)cudaFree(data_);
}
DeviceTensor::DeviceTensor(DeviceTensor&& other) noexcept
    : shape_(std::move(other.shape_)),size_(std::exchange(other.size_,0)),
      data_(std::exchange(other.data_,nullptr)) { other.shape_.clear(); }
DeviceTensor& DeviceTensor::operator=(DeviceTensor&& other) noexcept {
    if (this!=&other) {
        if (data_) (void)cudaFree(data_);
        shape_=std::move(other.shape_);
        size_=std::exchange(other.size_,0);
        data_=std::exchange(other.data_,nullptr);
        other.shape_.clear();
    }
    return *this;
}
DeviceTensor upload(const Tensor& host) {
    if (!host.size()) throw std::invalid_argument("empty host tensor");
    DeviceTensor result(host.shape());
    checked(cudaMemcpy(result.data(),host.data(),host.size()*sizeof(float),cudaMemcpyHostToDevice),
            "host to device copy");
    return result;
}
Tensor download(const DeviceTensor& device) {
    require_valid(device);
    Tensor result(device.shape());
    checked(cudaMemcpy(result.data(),device.data(),device.size()*sizeof(float),cudaMemcpyDeviceToHost),
            "device to host copy");
    return result;
}
DeviceTensor add(const DeviceTensor& a,const DeviceTensor& b) {
    require_valid(a); require_valid(b);
    if (a.shape()!=b.shape()) throw std::invalid_argument("shape mismatch");
    DeviceTensor result(a.shape());
    add_kernel<<<blocks(a.size()),threads>>>(a.data(),b.data(),result.data(),a.size());
    finish();
    return result;
}
DeviceTensor scale(const DeviceTensor& a,float factor) {
    require_valid(a);
    DeviceTensor result(a.shape());
    scale_kernel<<<blocks(a.size()),threads>>>(a.data(),result.data(),factor,a.size());
    finish();
    return result;
}
DeviceTensor matmul(const DeviceTensor& a,const DeviceTensor& b) {
    require_valid(a); require_valid(b);
    if (a.shape().size()!=2 || b.shape().size()!=2 || a.shape()[1]!=b.shape()[0])
        throw std::invalid_argument("matrix shapes are incompatible");
    const auto m=a.shape()[0], k=a.shape()[1], n=b.shape()[1];
    DeviceTensor result({m,n});
    matmul_kernel<<<blocks(result.size()),threads>>>(a.data(),b.data(),result.data(),m,k,n);
    finish();
    return result;
}
DeviceTensor matmul_tiled(const DeviceTensor& a,const DeviceTensor& b) {
    require_valid(a); require_valid(b);
    if (a.shape().size()!=2 || b.shape().size()!=2 || a.shape()[1]!=b.shape()[0])
        throw std::invalid_argument("matrix shapes are incompatible");
    const auto m=a.shape()[0], k=a.shape()[1], n=b.shape()[1];
    DeviceTensor result({m,n});
    const auto tiles=((m-1)/tile+1)*((n-1)/tile+1);
    const auto grid=static_cast<unsigned>(std::min(tiles,std::size_t{65535}));
    matmul_tiled_kernel<<<grid,dim3(tile,tile)>>>(a.data(),b.data(),result.data(),m,k,n);
    finish();
    return result;
}

Stream::Stream() { checked(cudaStreamCreateWithFlags(&handle_,cudaStreamNonBlocking),"cudaStreamCreate"); }
Stream::~Stream() noexcept {
    if(handle_) {
        // Best effort cleanup; explicit synchronize() is how callers observe errors.
        (void)cudaStreamSynchronize(handle_);
        (void)cudaStreamDestroy(handle_);
    }
}
void Stream::synchronize() const { checked(cudaStreamSynchronize(handle_),"cudaStreamSynchronize"); }
void Stream::wait(const Event& event) const {
    if(!event.recorded_) throw std::invalid_argument("event has not been recorded");
    checked(cudaStreamWaitEvent(handle_,event.handle_,0),"cudaStreamWaitEvent");
}
Event::Event() { checked(cudaEventCreate(&handle_),"cudaEventCreate"); }
Event::~Event() noexcept { if(handle_) (void)cudaEventDestroy(handle_); }
void Event::record(const Stream& stream) {
    checked(cudaEventRecord(handle_,stream.native_handle()),"cudaEventRecord");
    recorded_=true;
}
void Event::synchronize() const {
    if(!recorded_) throw std::invalid_argument("event has not been recorded");
    checked(cudaEventSynchronize(handle_),"cudaEventSynchronize");
}
bool Event::ready() const {
    if(!recorded_) throw std::invalid_argument("event has not been recorded");
    auto result=cudaEventQuery(handle_);
    if(result==cudaErrorNotReady) return false;
    checked(result,"cudaEventQuery");
    return true;
}
float Event::elapsed_ms(const Event& start,const Event& stop) {
    if(!start.recorded_ || !stop.recorded_) throw std::invalid_argument("event has not been recorded");
    float ms=0.0f;
    checked(cudaEventElapsedTime(&ms,start.handle_,stop.handle_),"cudaEventElapsedTime");
    return ms;
}
PinnedTensor::PinnedTensor(std::vector<std::size_t> shape)
    : shape_(std::move(shape)),size_(count(shape_)) {
    checked(cudaMallocHost(reinterpret_cast<void**>(&data_),size_*sizeof(float)),"cudaMallocHost");
}
PinnedTensor::~PinnedTensor() noexcept { if(data_) (void)cudaFreeHost(data_); }
PinnedTensor::PinnedTensor(PinnedTensor&& other) noexcept
    : shape_(std::move(other.shape_)),size_(std::exchange(other.size_,0)),
      data_(std::exchange(other.data_,nullptr)) { other.shape_.clear(); }
PinnedTensor& PinnedTensor::operator=(PinnedTensor&& other) noexcept {
    if(this!=&other) {
        if(data_) (void)cudaFreeHost(data_);
        shape_=std::move(other.shape_);
        size_=std::exchange(other.size_,0);
        data_=std::exchange(other.data_,nullptr);
        other.shape_.clear();
    }
    return *this;
}
namespace {
void copy_shape(const PinnedTensor& host,const DeviceTensor& device) {
    require_valid(device);
    if(!host.size() || host.shape()!=device.shape()) throw std::invalid_argument("copy shape mismatch");
}
void output_shape(const DeviceTensor& a,const DeviceTensor& out) {
    require_valid(a); require_valid(out);
    if(a.shape()!=out.shape() || a.data()==out.data()) throw std::invalid_argument("invalid output shape or alias");
}
void matrix_output(const DeviceTensor& a,const DeviceTensor& b,const DeviceTensor& out) {
    require_valid(a); require_valid(b); require_valid(out);
    if(a.shape().size()!=2 || b.shape().size()!=2 || out.shape().size()!=2 ||
       a.shape()[1]!=b.shape()[0] || out.shape()[0]!=a.shape()[0] || out.shape()[1]!=b.shape()[1] ||
       a.data()==out.data() || b.data()==out.data()) throw std::invalid_argument("invalid matrix output");
}
void launch_checked() { checked(cudaGetLastError(),"async kernel launch"); }
}
void upload_async(const PinnedTensor& host,DeviceTensor& device,const Stream& stream) {
    copy_shape(host,device);
    checked(cudaMemcpyAsync(device.data(),host.data(),host.size()*sizeof(float),
                             cudaMemcpyHostToDevice,stream.native_handle()),"async upload");
}
void download_async(const DeviceTensor& device,PinnedTensor& host,const Stream& stream) {
    copy_shape(host,device);
    checked(cudaMemcpyAsync(host.data(),device.data(),host.size()*sizeof(float),
                             cudaMemcpyDeviceToHost,stream.native_handle()),"async download");
}
void add_async(const DeviceTensor& a,const DeviceTensor& b,DeviceTensor& out,const Stream& stream) {
    output_shape(a,out); output_shape(b,out);
    add_kernel<<<blocks(a.size()),threads,0,stream.native_handle()>>>(a.data(),b.data(),out.data(),a.size());
    launch_checked();
}
void scale_async(const DeviceTensor& a,float factor,DeviceTensor& out,const Stream& stream) {
    output_shape(a,out);
    scale_kernel<<<blocks(a.size()),threads,0,stream.native_handle()>>>(a.data(),out.data(),factor,a.size());
    launch_checked();
}
void matmul_async(const DeviceTensor& a,const DeviceTensor& b,DeviceTensor& out,const Stream& stream) {
    matrix_output(a,b,out);
    matmul_kernel<<<blocks(out.size()),threads,0,stream.native_handle()>>>(
        a.data(),b.data(),out.data(),a.shape()[0],a.shape()[1],b.shape()[1]);
    launch_checked();
}
void matmul_tiled_async(const DeviceTensor& a,const DeviceTensor& b,DeviceTensor& out,const Stream& stream) {
    matrix_output(a,b,out);
    const auto m=a.shape()[0], k=a.shape()[1], n=b.shape()[1];
    const auto tiles=((m-1)/tile+1)*((n-1)/tile+1);
    const auto grid=static_cast<unsigned>(std::min(tiles,std::size_t{65535}));
    matmul_tiled_kernel<<<grid,dim3(tile,tile),0,stream.native_handle()>>>(a.data(),b.data(),out.data(),m,k,n);
    launch_checked();
}
}
