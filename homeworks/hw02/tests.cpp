#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <type_traits>

#include "gpu.hpp"

using namespace gpu;

GPUManager& mgr() {
    static GPUManager m;
    return m;
}

template <typename T>
std::vector<T> random_vec(std::size_t n, double lo, double hi, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(lo, hi);
    std::vector<T> v(n);
    for (auto& x : v) x = static_cast<T>(dist(gen));
    return v;
}

template <typename T>
double tol() {
    if constexpr (std::is_same_v<T, float>) return 1e-5;
    if constexpr (std::is_same_v<T, double>) return 1e-12;
    return 0;
}

template <typename T, typename U>
void expect_near(const std::vector<T>& got, const std::vector<U>& want,
                 double rtol, double atol = 0) {
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        double g = got[i], w = want[i];
        ASSERT_LE(std::abs(g - w), atol + rtol * std::abs(w)) << "index " << i;
    }
}

template <typename T>
class Ops : public ::testing::Test {};
using Types = ::testing::Types<int32_t, float, double>;
TYPED_TEST_SUITE(Ops, Types);

const std::vector<std::size_t> kSizes = {1, 63, 64, 65, 1000, 1'000'003};
const std::vector<std::size_t> kLocals = {32, 64, 256, 1024};

TYPED_TEST(Ops, Roundtrip) {
    using T = TypeParam;
    auto v = random_vec<T>(1000, -100, 100, 1);
    EXPECT_EQ(mgr().load_1d(v).store(), v);
    auto m = mgr().load_2d(v, 25, 40);
    EXPECT_EQ(m.rows(), 25u);
    EXPECT_EQ(m.cols(), 40u);
    EXPECT_EQ(m.store(), v);
    EXPECT_TRUE(mgr().load_1d(std::vector<T>{}).store().empty());
}

TYPED_TEST(Ops, Arithmetic) {
    using T = TypeParam;
    for (auto n : kSizes) {
        for (auto local : kLocals) {
            auto a = random_vec<T>(n, -1000, 1000, 2),
                 b = random_vec<T>(n, 1, 100, 3);
            auto ga = mgr().load_1d(a), gb = mgr().load_1d(b);
            std::vector<T> add(n), sub(n), mul(n), div(n);
            for (std::size_t i = 0; i < n; ++i) {
                add[i] = a[i] + b[i];
                sub[i] = a[i] - b[i];
                mul[i] = a[i] * b[i];
                div[i] = a[i] / b[i];
            }
            SCOPED_TRACE("n=" + std::to_string(n) +
                         " local=" + std::to_string(local));
            expect_near(gpu_add(ga, gb, local).store(), add, tol<T>());
            expect_near(gpu_sub(ga, gb, local).store(), sub, tol<T>());
            expect_near(gpu_mul(ga, gb, local).store(), mul, tol<T>());
            expect_near(gpu_div(ga, gb, local).store(), div, tol<T>());
        }
    }
}

TYPED_TEST(Ops, Activations) {
    using T = TypeParam;
    using F = typename Act<T>::type;
    for (auto n : kSizes) {
        auto a = random_vec<T>(n, -10, 10, 4);
        std::vector<F> silu(n), gelu(n);
        for (std::size_t i = 0; i < n; ++i) {
            F x = static_cast<F>(a[i]);
            silu[i] = x / (F(1) + std::exp(-x));
            gelu[i] = F(0.5) * x *
                      (F(1) + std::tanh(F(0.7978845608028654) *
                                        (x + F(0.044715) * x * x * x)));
        }
        auto ga = mgr().load_1d(a);
        double t = std::is_same_v<F, float> ? 1e-5 : 1e-12;
        expect_near(gpu_silu(ga).store(), silu, t, t);
        expect_near(gpu_gelu(ga).store(), gelu, t, t);
    }
}

TYPED_TEST(Ops, SumMean) {
    using T = TypeParam;
    for (auto n : kSizes) {
        for (auto local : kLocals) {
            auto a = random_vec<T>(n, -100, 100, 5);
            double want = 0;
            for (T x : a) want += x;
            auto ga = mgr().load_1d(a);
            SCOPED_TRACE("n=" + std::to_string(n) +
                         " local=" + std::to_string(local));
            double t = std::is_same_v<T, float> ? 1e-4 : tol<T>();
            double atol =
                std::is_same_v<T, float> ? 1e-3 * std::sqrt(double(n)) : 1e-9;
            EXPECT_NEAR(double(gpu_sum(ga, local)), want,
                        atol + t * std::abs(want));
            EXPECT_NEAR(gpu_mean(ga, local), want / n,
                        (atol + t * std::abs(want)) / n);
        }
    }
}

TEST(Ops, SumInt32NoOverflow) {
    std::vector<int32_t> a(1 << 20, 2'000'000'000);
    EXPECT_EQ(gpu_sum(mgr().load_1d(a)), int64_t(2'000'000'000) * (1 << 20));
}

TYPED_TEST(Ops, Matmul) {
    using T = TypeParam;
    struct Shape {
        std::size_t m, k, n;
    };
    for (auto [M, K, N] : {Shape{1, 1, 1}, Shape{17, 33, 9}, Shape{64, 64, 64},
                           Shape{129, 65, 257}}) {
        auto a = random_vec<T>(M * K, -10, 10, 6),
             b = random_vec<T>(K * N, -10, 10, 7);
        std::vector<double> want(M * N, 0);
        for (std::size_t i = 0; i < M; ++i)
            for (std::size_t k = 0; k < K; ++k)
                for (std::size_t j = 0; j < N; ++j)
                    want[i * N + j] +=
                        double(a[i * K + k]) * double(b[k * N + j]);
        auto ga = mgr().load_2d(a, M, K), gb = mgr().load_2d(b, K, N);
        for (std::size_t tile : {0, 8, 16, 32}) {
            SCOPED_TRACE("shape " + std::to_string(M) + "x" +
                         std::to_string(K) + "x" + std::to_string(N) +
                         " tile=" + std::to_string(tile));
            auto c = gpu_matmul(ga, gb, tile);
            EXPECT_EQ(c.rows(), M);
            EXPECT_EQ(c.cols(), N);
            expect_near(c.store(), want, tol<T>(),
                        std::is_same_v<T, float> ? 1e-3 : 1e-9);
        }
    }
}

TEST(Ops, Errors) {
    auto a = mgr().load_1d(std::vector<float>(10)),
         b = mgr().load_1d(std::vector<float>(11));
    EXPECT_THROW(gpu_add(a, b), std::invalid_argument);
    EXPECT_THROW(gpu_matmul(a, b), std::invalid_argument);
    EXPECT_THROW(gpu_mean(mgr().load_1d(std::vector<float>{})),
                 std::invalid_argument);
    EXPECT_THROW(mgr().load_2d(std::vector<float>(10), 3, 3),
                 std::invalid_argument);
}

TEST(Ops, BufferOutlivesManager) {
    GpuBuffer<float> b;
    {
        GPUManager m;
        b = gpu_add(m.load_1d(std::vector<float>{1, 2}),
                    m.load_1d(std::vector<float>{3, 4}));
    }
    EXPECT_EQ(b.store(), (std::vector<float>{4, 6}));
}
