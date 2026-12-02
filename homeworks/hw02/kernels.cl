#ifdef cl_khr_fp64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif

#define BINARY(name, expr)                                                              \
    __kernel void name(__global const T* a, __global const T* b, __global T* c, uint n) { \
        uint i = get_global_id(0);                                                      \
        if (i < n) {                                                                    \
            T x = a[i], y = b[i];                                                       \
            c[i] = expr;                                                                \
        }                                                                               \
    }

#define UNARY(name, expr)                                                \
    __kernel void name(__global const T* a, __global OUT* c, uint n) {   \
        uint i = get_global_id(0);                                       \
        if (i < n) {                                                     \
            OUT x = (OUT)a[i];                                           \
            c[i] = expr;                                                 \
        }                                                                \
    }

BINARY(add, x + y)
BINARY(sub, x - y)
BINARY(mul, x * y)
BINARY(divide, x / y)

UNARY(silu, x / ((OUT)1 + exp(-x)))
UNARY(gelu, (OUT)0.5 * x * ((OUT)1 + tanh((OUT)0.7978845608028654 * (x + (OUT)0.044715 * x * x * x))))

inline ACC block_reduce(ACC v, __local ACC* s) {
    uint lid = get_local_id(0);
    s[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint k = WG_SIZE / 2; k > 0; k >>= 1) {
        if (lid < k) s[lid] += s[lid + k];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return s[0];
}

#define REDUCE(name, IN)                                                          \
    __kernel void name(__global const IN* data, __global ACC* out, uint n) {      \
        __local ACC s[WG_SIZE];                                                   \
        ACC sum = 0;                                                              \
        for (uint i = get_global_id(0); i < n; i += get_global_size(0)) sum += data[i]; \
        sum = block_reduce(sum, s);                                               \
        if (get_local_id(0) == 0) out[get_group_id(0)] = sum;                     \
    }

REDUCE(reduce_first, T)
REDUCE(reduce_next, ACC)

__kernel void matmul_naive(__global const T* A, __global const T* B, __global T* C, uint M, uint N, uint K) {
    uint row = get_global_id(1), col = get_global_id(0);
    if (row >= M || col >= N) return;
    T acc = 0;
    for (uint k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}

__kernel void matmul_tiled(__global const T* A, __global const T* B, __global T* C, uint M, uint N, uint K) {
    __local T As[TILE][TILE];
    __local T Bs[TILE][TILE];
    uint lr = get_local_id(1), lc = get_local_id(0);
    uint row = get_global_id(1), col = get_global_id(0);
    T acc = 0;
    for (uint t = 0; t < K; t += TILE) {
        As[lr][lc] = (row < M && t + lc < K) ? A[row * K + t + lc] : 0;
        Bs[lr][lc] = (t + lr < K && col < N) ? B[(t + lr) * N + col] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0; k < TILE; ++k) acc += As[lr][k] * Bs[k][lc];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < M && col < N) C[row * N + col] = acc;
}
