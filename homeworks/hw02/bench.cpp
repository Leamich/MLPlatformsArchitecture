#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>

#include "gpu.hpp"

using namespace gpu;

GPUManager g;

struct Time {
    double wall, kernel;
};

Time measure(const std::function<void()>& f) {
    using clock = std::chrono::steady_clock;
    auto batch = [&](int reps) {
        g.kernel_seconds();
        auto t0 = clock::now();
        for (int i = 0; i < reps; ++i) f();
        g.sync();
        double wall = std::chrono::duration<double>(clock::now() - t0).count();
        return Time{wall / reps, g.kernel_seconds() / reps};
    };
    batch(1);
    int reps = std::clamp(int(0.04 / std::max(batch(1).wall, 1e-9)), 1, 200);
    Time best = batch(reps);
    for (int i = 0; i < 4; ++i) {
        Time t = batch(reps);
        if (t.wall < best.wall) best = t;
    }
    return best;
}

template <typename T>
std::vector<T> random_vec(std::size_t n) {
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(1, 10);
    std::vector<T> v(n);
    for (auto& x : v) x = T(dist(gen));
    return v;
}

const char* kOps[] = {"add", "sub", "mul", "div", "silu", "gelu", "sum"};

template <typename T>
std::function<void()> op(const std::string& name, const GpuBuffer<T>& a,
                         const GpuBuffer<T>& b, std::size_t local) {
    if (name == "add") return [=] { gpu_add(a, b, local); };
    if (name == "sub") return [=] { gpu_sub(a, b, local); };
    if (name == "mul") return [=] { gpu_mul(a, b, local); };
    if (name == "div") return [=] { gpu_div(a, b, local); };
    if (name == "silu") return [=] { gpu_silu(a, local); };
    if (name == "gelu") return [=] { gpu_gelu(a, local); };
    return [=] { gpu_sum(a, local); };
}

void header(const char* first, const std::vector<std::string>& cols) {
    std::printf("| %s |", first);
    for (auto& c : cols) std::printf(" %s |", c.c_str());
    std::printf("\n|---|");
    for (std::size_t i = 0; i < cols.size(); ++i) std::printf("---|");
    std::printf("\n");
}

template <typename T>
void local_sweep(const char* type, std::size_t n,
                 const std::vector<std::size_t>& locals) {
    auto a = g.load_1d(random_vec<T>(n)), b = g.load_1d(random_vec<T>(n));
    for (auto name : kOps) {
        std::printf("| %s %s |", name, type);
        for (auto local : locals)
            std::printf(" %.2f |",
                        n / measure(op<T>(name, a, b, local)).kernel / 1e9);
        std::printf("\n");
        std::fflush(stdout);
    }
}

template <typename T>
void size_sweep(const char* type, const std::vector<std::size_t>& sizes) {
    std::vector<std::vector<Time>> res(std::size(kOps));
    for (auto n : sizes) {
        auto a = g.load_1d(random_vec<T>(n)), b = g.load_1d(random_vec<T>(n));
        for (std::size_t i = 0; i < std::size(kOps); ++i)
            res[i].push_back(measure(op<T>(kOps[i], a, b, 256)));
    }
    for (std::size_t i = 0; i < std::size(kOps); ++i) {
        std::printf("| %s %s |", kOps[i], type);
        for (std::size_t j = 0; j < sizes.size(); ++j)
            std::printf(" %.2f / %.2f |", sizes[j] / res[i][j].kernel / 1e9,
                        sizes[j] / res[i][j].wall / 1e9);
        std::printf("\n");
    }
    std::fflush(stdout);
}

template <typename T>
void matmul_rows(const char* type) {
    for (std::size_t n : {256, 512, 1024, 2048}) {
        auto a = g.load_2d(random_vec<T>(n * n), n, n),
             b = g.load_2d(random_vec<T>(n * n), n, n);
        std::printf("| %s %zu |", type, n);
        for (std::size_t tile : {0, 8, 16, 32})
            std::printf(" %.1f |", 2.0 * n * n * n / measure([&] {
                                                         gpu_matmul(a, b, tile);
                                                     }).kernel /
                                       1e9);
        std::printf("\n");
        std::fflush(stdout);
    }
}

template <typename T>
void transfer_rows(const char* type, const std::vector<std::size_t>& sizes) {
    std::printf("| %s |", type);
    for (auto n : sizes) {
        auto v = random_vec<T>(n);
        auto b = g.load_1d(v);
        double gb = n * sizeof(T) / 1e9;
        std::printf(" %.1f / %.1f |", gb / measure([&] { g.load_1d(v); }).wall,
                    gb / measure([&] { b.store(); }).wall);
    }
    std::printf("\n");
}

std::vector<std::string> pow2_names(const std::vector<std::size_t>& v) {
    std::vector<std::string> out;
    for (auto n : v) out.push_back("2^" + std::to_string(int(std::log2(n))));
    return out;
}

int main() {
    std::printf("Device: %s\n\n", g.device_name().c_str());
    g.set_profiling(true);

    std::vector<std::size_t> locals = {32, 64, 128, 256, 512, 1024};
    std::vector<std::string> local_names;
    for (auto l : locals) local_names.push_back(std::to_string(l));
    std::printf("## Local size sweep, n = 2^24, kernel Gelem/s\n\n");
    header("op", local_names);
    local_sweep<int32_t>("int32", 1 << 24, locals);
    local_sweep<float>("float", 1 << 24, locals);
    local_sweep<double>("double", 1 << 24, locals);

    std::vector<std::size_t> sizes = {1 << 12, 1 << 16, 1 << 20, 1 << 22,
                                      1 << 24};
    std::printf("\n## Size sweep, local = 256, Gelem/s: kernel / API call\n\n");
    header("op", pow2_names(sizes));
    size_sweep<int32_t>("int32", sizes);
    size_sweep<float>("float", sizes);
    size_sweep<double>("double", sizes);

    std::printf("\n## Matmul N x N x N, kernel GFLOP/s\n\n");
    header("type N", {"naive", "tile 8", "tile 16", "tile 32"});
    matmul_rows<int32_t>("int32");
    matmul_rows<float>("float");
    matmul_rows<double>("double");

    std::printf("\n## Transfer GB/s: load (H2D) / store (D2H)\n\n");
    header("type", pow2_names(sizes));
    transfer_rows<int32_t>("int32", sizes);
    transfer_rows<float>("float", sizes);
    transfer_rows<double>("double", sizes);
}
