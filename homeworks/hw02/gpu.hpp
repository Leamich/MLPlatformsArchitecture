#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gpu {

namespace detail {
struct Runtime;
struct BufferImpl;
}  // namespace detail

template <typename T>
struct Acc {
    using type = T;
};
template <>
struct Acc<int32_t> {
    using type = int64_t;
};
template <typename T>
struct Act {
    using type = T;
};
template <>
struct Act<int32_t> {
    using type = float;
};

template <typename T>
class GpuBuffer {
   public:
    explicit GpuBuffer(std::shared_ptr<detail::BufferImpl> impl = {})
        : impl_(std::move(impl)) {}

    std::size_t rows() const;
    std::size_t cols() const;
    std::size_t size() const { return rows() * cols(); }
    std::vector<T> store() const;

    const std::shared_ptr<detail::BufferImpl>& impl() const { return impl_; }

   private:
    std::shared_ptr<detail::BufferImpl> impl_;
};

class GPUManager {
   public:
    explicit GPUManager(const std::string& vendor = "", int index = 0);

    template <typename T>
    GpuBuffer<T> load_1d(const std::vector<T>& data);
    template <typename T>
    GpuBuffer<T> load_2d(const std::vector<T>& data, std::size_t rows,
                         std::size_t cols);

    void sync();
    std::string device_name() const;
    bool supports_fp64() const;

    void set_profiling(bool on);
    double kernel_seconds();  // sum of kernel times since the last call, waits
                              // for the queue

   private:
    std::shared_ptr<detail::Runtime> rt_;
};

template <typename T>
GpuBuffer<T> gpu_add(const GpuBuffer<T>& a, const GpuBuffer<T>& b,
                     std::size_t local = 256);
template <typename T>
GpuBuffer<T> gpu_sub(const GpuBuffer<T>& a, const GpuBuffer<T>& b,
                     std::size_t local = 256);
template <typename T>
GpuBuffer<T> gpu_mul(const GpuBuffer<T>& a, const GpuBuffer<T>& b,
                     std::size_t local = 256);
template <typename T>
GpuBuffer<T> gpu_div(const GpuBuffer<T>& a, const GpuBuffer<T>& b,
                     std::size_t local = 256);

template <typename T>
typename Acc<T>::type gpu_sum(const GpuBuffer<T>& a, std::size_t local = 256);
template <typename T>
double gpu_mean(const GpuBuffer<T>& a, std::size_t local = 256);

template <typename T>
GpuBuffer<typename Act<T>::type> gpu_silu(const GpuBuffer<T>& a,
                                          std::size_t local = 256);
template <typename T>
GpuBuffer<typename Act<T>::type> gpu_gelu(const GpuBuffer<T>& a,
                                          std::size_t local = 256);

// tile == 0 -> naive kernel
template <typename T>
GpuBuffer<T> gpu_matmul(const GpuBuffer<T>& a, const GpuBuffer<T>& b,
                        std::size_t tile = 16);

}  // namespace gpu
