#define CL_HPP_TARGET_OPENCL_VERSION 300
#define CL_HPP_ENABLE_EXCEPTIONS
#include "gpu.hpp"

#include <CL/opencl.hpp>
#include <algorithm>
#include <map>
#include <stdexcept>

namespace gpu {

namespace {

const char* kSource =
#include "kernels.cl.inc"
    ;

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    return s;
}

template <typename T>
struct ClTypes;
template <>
struct ClTypes<int32_t> {
    static constexpr const char *t = "int", *acc = "long", *out = "float";
};
template <>
struct ClTypes<float> {
    static constexpr const char *t = "float", *acc = "float", *out = "float";
};
template <>
struct ClTypes<double> {
    static constexpr const char *t = "double", *acc = "double", *out = "double";
};

std::size_t round_up(std::size_t n, std::size_t m) {
    return (n + m - 1) / m * m;
}

}  // namespace

namespace detail {

struct Runtime {
    cl::Device device;
    cl::Context context;
    cl::CommandQueue queue;
    bool fp64 = false;
    bool profiling = false;
    std::vector<cl::Event> events;
    std::map<std::string, cl::Program> programs;
    std::map<std::string, cl::Kernel> kernels;

    ~Runtime() { queue.finish(); }

    void launch(const cl::Kernel& k, const cl::NDRange& global,
                const cl::NDRange& local) {
        cl::Event e;
        queue.enqueueNDRangeKernel(k, cl::NullRange, global, local, nullptr,
                                   profiling ? &e : nullptr);
        if (profiling) events.push_back(e);
    }

    template <typename T>
    cl::Kernel kernel(const std::string& name, std::size_t wg = 256,
                      std::size_t tile = 16) {
        if (std::is_same_v<T, double> && !fp64)
            throw std::runtime_error("device does not support double");
        using C = ClTypes<T>;
        std::string opts = std::string("-DT=") + C::t + " -DACC=" + C::acc +
                           " -DOUT=" + C::out +
                           " -DWG_SIZE=" + std::to_string(wg) +
                           " -DTILE=" + std::to_string(tile);
        std::string key = opts + " " + name;
        if (auto it = kernels.find(key); it != kernels.end()) return it->second;

        auto pit = programs.find(opts);
        if (pit == programs.end()) {
            cl::Program program(context, kSource);
            try {
                program.build({device}, opts.c_str());
            } catch (const cl::BuildError&) {
                throw std::runtime_error(
                    "kernel build failed:\n" +
                    program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device));
            }
            pit = programs.emplace(opts, program).first;
        }
        return kernels.emplace(key, cl::Kernel(pit->second, name.c_str()))
            .first->second;
    }
};

struct BufferImpl {
    std::shared_ptr<Runtime> rt;
    cl::Buffer mem;
    std::size_t rows, cols;
};

}  // namespace detail

namespace {

template <typename T>
GpuBuffer<T> make_buffer(const std::shared_ptr<detail::Runtime>& rt,
                         std::size_t rows, std::size_t cols) {
    cl::Buffer mem;
    if (rows * cols)
        mem =
            cl::Buffer(rt->context, CL_MEM_READ_WRITE, rows * cols * sizeof(T));
    return GpuBuffer<T>(std::make_shared<detail::BufferImpl>(
        detail::BufferImpl{rt, mem, rows, cols}));
}

template <typename T>
const cl::Buffer& mem(const GpuBuffer<T>& b) {
    return b.impl()->mem;
}

template <typename T>
detail::Runtime& runtime(const GpuBuffer<T>& b) {
    if (!b.impl()) throw std::invalid_argument("empty GpuBuffer");
    return *b.impl()->rt;
}

template <typename Out, typename T, typename... Rest>
GpuBuffer<Out> map(const std::string& name, std::size_t local,
                   const GpuBuffer<T>& a, const Rest&... rest) {
    detail::Runtime& rt = runtime(a);
    if (((rest.rows() != a.rows() || rest.cols() != a.cols()) || ...))
        throw std::invalid_argument("shape mismatch");
    auto out = make_buffer<Out>(a.impl()->rt, a.rows(), a.cols());
    const std::size_t n = a.size();
    if (n == 0) return out;

    auto k = rt.kernel<T>(name);
    cl_uint i = 0;
    k.setArg(i++, mem(a));
    (k.setArg(i++, mem(rest)), ...);
    k.setArg(i++, mem(out));
    k.setArg(i++, static_cast<cl_uint>(n));
    rt.launch(k, cl::NDRange(round_up(n, local)), cl::NDRange(local));
    return out;
}

}  // namespace

template <typename T>
std::size_t GpuBuffer<T>::rows() const {
    return impl_ ? impl_->rows : 0;
}
template <typename T>
std::size_t GpuBuffer<T>::cols() const {
    return impl_ ? impl_->cols : 0;
}

template <typename T>
std::vector<T> GpuBuffer<T>::store() const {
    std::vector<T> out(size());
    if (!out.empty())
        impl_->rt->queue.enqueueReadBuffer(impl_->mem, CL_TRUE, 0,
                                           out.size() * sizeof(T), out.data());
    return out;
}

GPUManager::GPUManager(const std::string& vendor, int index) {
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    std::vector<cl::Device> found;
    for (auto& p : platforms) {
        std::vector<cl::Device> devices;
        try {
            p.getDevices(CL_DEVICE_TYPE_GPU, &devices);
        } catch (const cl::Error&) {
            continue;
        }
        for (auto& d : devices) {
            auto name = lower(p.getInfo<CL_PLATFORM_NAME>() + " " +
                              d.getInfo<CL_DEVICE_VENDOR>());
            if (name.find(lower(vendor)) != std::string::npos)
                found.push_back(d);
        }
    }
    if (index < 0 || index >= static_cast<int>(found.size()))
        throw std::runtime_error("GPU device '" + vendor + "' #" +
                                 std::to_string(index) + " not found");

    rt_ = std::make_shared<detail::Runtime>();
    rt_->device = found[index];
    rt_->context = cl::Context(rt_->device);
    rt_->queue =
        cl::CommandQueue(rt_->context, rt_->device, CL_QUEUE_PROFILING_ENABLE);
    rt_->fp64 = rt_->device.getInfo<CL_DEVICE_EXTENSIONS>().find(
                    "cl_khr_fp64") != std::string::npos;
}

template <typename T>
GpuBuffer<T> GPUManager::load_2d(const std::vector<T>& data, std::size_t rows,
                                 std::size_t cols) {
    if (data.size() != rows * cols)
        throw std::invalid_argument("load_2d: size != rows * cols");
    auto b = make_buffer<T>(rt_, rows, cols);
    if (!data.empty())
        rt_->queue.enqueueWriteBuffer(mem(b), CL_TRUE, 0,
                                      data.size() * sizeof(T), data.data());
    return b;
}

template <typename T>
GpuBuffer<T> GPUManager::load_1d(const std::vector<T>& data) {
    return load_2d(data, 1, data.size());
}

void GPUManager::sync() { rt_->queue.finish(); }
std::string GPUManager::device_name() const {
    return rt_->device.getInfo<CL_DEVICE_NAME>();
}
bool GPUManager::supports_fp64() const { return rt_->fp64; }

void GPUManager::set_profiling(bool on) {
    rt_->profiling = on;
    rt_->events.clear();
}

double GPUManager::kernel_seconds() {
    sync();
    double ns = 0;
    for (auto& e : rt_->events)
        ns += e.getProfilingInfo<CL_PROFILING_COMMAND_END>() -
              e.getProfilingInfo<CL_PROFILING_COMMAND_START>();
    rt_->events.clear();
    return ns * 1e-9;
}

template <typename T>
GpuBuffer<T> gpu_add(const GpuBuffer<T>& a, const GpuBuffer<T>& b,
                     std::size_t l) {
    return map<T>("add", l, a, b);
}
template <typename T>
GpuBuffer<T> gpu_sub(const GpuBuffer<T>& a, const GpuBuffer<T>& b,
                     std::size_t l) {
    return map<T>("sub", l, a, b);
}
template <typename T>
GpuBuffer<T> gpu_mul(const GpuBuffer<T>& a, const GpuBuffer<T>& b,
                     std::size_t l) {
    return map<T>("mul", l, a, b);
}
template <typename T>
GpuBuffer<T> gpu_div(const GpuBuffer<T>& a, const GpuBuffer<T>& b,
                     std::size_t l) {
    return map<T>("divide", l, a, b);
}
template <typename T>
GpuBuffer<typename Act<T>::type> gpu_silu(const GpuBuffer<T>& a,
                                          std::size_t l) {
    return map<typename Act<T>::type>("silu", l, a);
}
template <typename T>
GpuBuffer<typename Act<T>::type> gpu_gelu(const GpuBuffer<T>& a,
                                          std::size_t l) {
    return map<typename Act<T>::type>("gelu", l, a);
}

template <typename T>
typename Acc<T>::type gpu_sum(const GpuBuffer<T>& a, std::size_t local) {
    using A = typename Acc<T>::type;
    detail::Runtime& rt = runtime(a);
    std::size_t n = a.size();
    if (n == 0) return 0;

    auto groups = [&](std::size_t len) {
        return std::min<std::size_t>((len + local - 1) / local, 1024);
    };
    std::size_t len = groups(n);
    cl::Buffer cur(rt.context, CL_MEM_READ_WRITE, len * sizeof(A));
    cl::Buffer next(rt.context, CL_MEM_READ_WRITE, len * sizeof(A));

    auto pass = [&](const char* name, const cl::Buffer& in, std::size_t in_len,
                    const cl::Buffer& out) {
        auto k = rt.kernel<T>(name, local);
        k.setArg(0, in);
        k.setArg(1, out);
        k.setArg(2, static_cast<cl_uint>(in_len));
        rt.launch(k, cl::NDRange(groups(in_len) * local), cl::NDRange(local));
    };
    pass("reduce_first", mem(a), n, cur);
    while (len > 1) {
        pass("reduce_next", cur, len, next);
        std::swap(cur, next);
        len = groups(len);
    }
    A result;
    rt.queue.enqueueReadBuffer(cur, CL_TRUE, 0, sizeof(A), &result);
    return result;
}

template <typename T>
double gpu_mean(const GpuBuffer<T>& a, std::size_t local) {
    if (a.size() == 0) throw std::invalid_argument("mean of empty buffer");
    return static_cast<double>(gpu_sum(a, local)) /
           static_cast<double>(a.size());
}

template <typename T>
GpuBuffer<T> gpu_matmul(const GpuBuffer<T>& a, const GpuBuffer<T>& b,
                        std::size_t tile) {
    detail::Runtime& rt = runtime(a);
    if (a.cols() != b.rows())
        throw std::invalid_argument("matmul: a.cols() != b.rows()");
    const std::size_t M = a.rows(), K = a.cols(), N = b.cols();
    auto c = make_buffer<T>(a.impl()->rt, M, N);
    if (M * N == 0) return c;
    if (K == 0) throw std::invalid_argument("matmul: K == 0");

    const std::size_t t = tile ? tile : 16;
    auto k = tile ? rt.kernel<T>("matmul_tiled", 256, tile)
                  : rt.kernel<T>("matmul_naive");
    k.setArg(0, mem(a));
    k.setArg(1, mem(b));
    k.setArg(2, mem(c));
    k.setArg(3, static_cast<cl_uint>(M));
    k.setArg(4, static_cast<cl_uint>(N));
    k.setArg(5, static_cast<cl_uint>(K));
    rt.launch(k, cl::NDRange(round_up(N, t), round_up(M, t)),
              cl::NDRange(t, t));
    return c;
}

#define INSTANTIATE(T)                                                         \
    template class GpuBuffer<T>;                                               \
    template GpuBuffer<T> GPUManager::load_1d(const std::vector<T>&);          \
    template GpuBuffer<T> GPUManager::load_2d(const std::vector<T>&,           \
                                              std::size_t, std::size_t);       \
    template GpuBuffer<T> gpu_add(const GpuBuffer<T>&, const GpuBuffer<T>&,    \
                                  std::size_t);                                \
    template GpuBuffer<T> gpu_sub(const GpuBuffer<T>&, const GpuBuffer<T>&,    \
                                  std::size_t);                                \
    template GpuBuffer<T> gpu_mul(const GpuBuffer<T>&, const GpuBuffer<T>&,    \
                                  std::size_t);                                \
    template GpuBuffer<T> gpu_div(const GpuBuffer<T>&, const GpuBuffer<T>&,    \
                                  std::size_t);                                \
    template Acc<T>::type gpu_sum(const GpuBuffer<T>&, std::size_t);           \
    template double gpu_mean(const GpuBuffer<T>&, std::size_t);                \
    template GpuBuffer<Act<T>::type> gpu_silu(const GpuBuffer<T>&,             \
                                              std::size_t);                    \
    template GpuBuffer<Act<T>::type> gpu_gelu(const GpuBuffer<T>&,             \
                                              std::size_t);                    \
    template GpuBuffer<T> gpu_matmul(const GpuBuffer<T>&, const GpuBuffer<T>&, \
                                     std::size_t);

INSTANTIATE(int32_t)
INSTANTIATE(float)
INSTANTIATE(double)

}  // namespace gpu
