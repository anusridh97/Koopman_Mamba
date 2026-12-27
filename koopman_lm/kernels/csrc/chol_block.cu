#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <optional>
#include <vector>

namespace {
// BEGIN DEVICE
constexpr unsigned kAll = 0xffffffffu;
constexpr int R = 32;
constexpr int Stride = R + 1;  // one shared-memory bank per lane in either orientation

// Prefix k > 0 stores k columns of q, followed by inv_d. Prefix 0 is
// the identity. There are no padding columns or per-token r x r factors.
__host__ __device__ constexpr int cache_rows(int s) {
    return s > 1 ? (s - 1) * (s + 2) / 2 : 0;
}

// One lane per feature. Shift the inclusive scan, rather than subtracting
// the current term, so it cannot leak into its own exclusive prefix.
template<bool Reverse>
__device__ __forceinline__ float exclusive(float a, int lane) {
    #pragma unroll
    for (int d = 1; d < R; d <<= 1) {
        const float other = Reverse ? __shfl_down_sync(kAll, a, d)
                                    : __shfl_up_sync(kAll, a, d);
        if (Reverse ? lane + d < R : lane >= d) a += other;
    }
    const float shifted = Reverse ? __shfl_down_sync(kAll, a, 1)
                                  : __shfl_up_sync(kAll, a, 1);
    return (Reverse ? lane == R - 1 : lane == 0) ? 0.f : shifted;
}

__device__ __forceinline__ float warp_sum(float a) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        a += __shfl_xor_sync(kAll, a, d);
    return a;
}

__device__ __forceinline__ float matvec(const float* a, float v, int lane, bool transpose) {
    float out = 0.f;
    #pragma unroll
    for (int j = 0; j < R; ++j) {
        const float vj = __shfl_sync(kAll, v, j);
        out = fmaf(a[transpose ? j * Stride + lane : lane * Stride + j], vj, out);
    }
    return out;
}

// Appendix C.3, positive rank-k update. Lane i owns row u_i of U = P Z.
// S_i^-1 = I - sum_{j<i} q_j q_j^T. Broadcast each newly normalized
// row and apply its rank-one correction to all later a_i in parallel.
// The leading k columns are the earlier writes of THIS token's prefix.
template<int S>
__device__ __forceinline__ float coefficients(
    const float (&u)[S], float (&q)[S], int lane, int k) {
    float inv_d = 1.f;
    #pragma unroll
    for (int l = 0; l < S; ++l) q[l] = u[l];
    if (!k) return inv_d;
    #pragma unroll 1
    for (int i = 0; i < R; ++i) {
        if (lane == i) {
            float d2 = 1.f;
            #pragma unroll
            for (int l = 0; l < S; ++l) d2 = fmaf(q[l], u[l], d2);
            inv_d = 1.f / sqrtf(d2);
            #pragma unroll
            for (int l = 0; l < S; ++l) q[l] *= inv_d;
        }
        float qi[S], projection = 0.f;
        #pragma unroll
        for (int l = 0; l < S; ++l) {
            qi[l] = __shfl_sync(kAll, q[l], i);
            projection = fmaf(qi[l], u[l], projection);
        }
        if (lane > i) {
            #pragma unroll
            for (int l = 0; l < S; ++l) q[l] = fmaf(-projection, qi[l], q[l]);
        }
    }
    return inv_d;
}

// Apply C^-T C^-1 without forming C, its inverse or an r x r token state.
// C^-1 is diag(1/d) - tril(Q U^T, -1). Its transpose uses a suffix scan.
template<int S>
__device__ __forceinline__ float solve_local(float x, const float (&u)[S],
    const float (&q)[S], float inv_d, int lane, int k) {
    float z = inv_d * x;
    #pragma unroll
    for (int l = 0; l < S; ++l)
        if (l < k) z = fmaf(-q[l], exclusive<false>(u[l] * x, lane), z);
    float result = inv_d * z;
    #pragma unroll
    for (int l = 0; l < S; ++l)
        if (l < k) result = fmaf(-u[l], exclusive<true>(q[l] * z, lane), result);
    return result;
}

// A CTA owns one (batch, block, head), a warp owns one token. P and W
// are the inverse Cholesky and whitened lag matrix at the block boundary.
// u_all holds P times the key preceding the block, followed by S-1 keys.
// Transposition reuses both solves and swaps the two sides of the lag edit.
template<int S, bool LoadCache>
__global__ void chol_block(const float* p, const float* w, const float* u_all,
                           const float* rhs, float* first, float* second, bool transpose,
                           float* cache) {
    const int lane = threadIdx.x % R;
    const int k = threadIdx.x / R;
    const long long tile = blockIdx.x;
    const long long idx = (tile * S + k) * R + lane;
    p += tile * R * R;
    w += tile * R * R;
    u_all += tile * S * R;
    // Each warp copies complete rows. Only the shared copies use padding.
    __shared__ float ps[R * Stride], ws[R * Stride];
    #pragma unroll
    for (int row = k; row < R; row += S) {
        ps[row * Stride + lane] = p[row * R + lane];
        ws[row * Stride + lane] = w[row * R + lane];
    }
    float u[S], q[S];
    #pragma unroll
    for (int l = 0; l < S; ++l)
        u[l] = l < k ? u_all[(l + 1) * R + lane] : 0.f;
    __syncthreads();
    float inv_d = 1.f;
    // cache_rows(k) is the sum of all row counts for prefixes 1..k-1.
    // k=0 never addresses the cache, including for the very first tile.
    const long long base = (tile * cache_rows(S) + cache_rows(k)) * R + lane;
    if constexpr (LoadCache) {
        if (k) inv_d = cache[base + k * R];
        #pragma unroll
        for (int l = 0; l < S; ++l)
            q[l] = l < k ? cache[base + l * R] : 0.f;
    } else {
        inv_d = coefficients(u, q, lane, k);
        if (cache && k) {
            #pragma unroll
            for (int l = 0; l < S; ++l)
                if (l < k) cache[base + l * R] = q[l];
            cache[base + k * R] = inv_d;
        }
    }
    const float a = solve_local(matvec(ps, rhs[idx], lane, false), u, q, inv_d, lane, k);
    first[idx] = matvec(ps, a, lane, true);
    float h = matvec(ws, a, lane, transpose);
    #pragma unroll
    for (int l = 0; l < S; ++l) {
        if (l < k) {
            const float prev = u_all[l * R + lane];
            const float dot = warp_sum((transpose ? u[l] : prev) * a);
            h = fmaf(transpose ? prev : u[l], dot, h);
        }
    }
    const float b = solve_local(h, u, q, inv_d, lane, k);
    second[idx] = matvec(ps, b, lane, true);
}
// END DEVICE

std::vector<torch::Tensor> apply_block(torch::Tensor p, torch::Tensor w,
    torch::Tensor u, torch::Tensor rhs, bool transpose,
    std::optional<torch::Tensor> saved) {
    for (const auto& a : {p, w, u, rhs}) {
        TORCH_CHECK(a.is_cuda() && a.device() == p.device() &&
                    a.scalar_type() == at::kFloat && a.is_contiguous() && a.dim() == 3,
                    "expected contiguous FP32 [tiles,rows,32] on the same CUDA device");
    }
    const auto n = p.size(0), s = rhs.size(1);
    TORCH_CHECK(n > 0 && n <= 2147483647LL && p.size(1) == R && p.size(2) == R &&
                w.sizes() == p.sizes() && u.sizes() == rhs.sizes() &&
                rhs.size(0) == n && rhs.size(2) == R, "invalid SKA tile dimensions");
    TORCH_CHECK(s == 4 || s == 8 || s == 16, "expected a Cholesky block size of 4, 8 or 16");
    float* cache = nullptr;
    if (saved) {
        TORCH_CHECK(saved->device() == p.device() && saved->scalar_type() == at::kFloat &&
                    saved->is_contiguous() && saved->dim() == 3 && saved->size(0) == n &&
                    saved->size(1) == cache_rows(s) && saved->size(2) == R,
                    "invalid packed Cholesky coefficient cache");
        cache = saved->data_ptr<float>();
    }
    const c10::cuda::CUDAGuard guard(p.device());
    auto first = torch::empty_like(rhs), second = torch::empty_like(rhs);
    const auto stream = c10::cuda::getCurrentCUDAStream();
    #define RUN_BLOCK(S, LOAD) chol_block<S, LOAD><<<n, S * R, 0, stream>>>( \
        p.data_ptr<float>(), w.data_ptr<float>(), u.data_ptr<float>(), \
        rhs.data_ptr<float>(), first.data_ptr<float>(), second.data_ptr<float>(), transpose, cache)
    #define DISPATCH(S) if (cache && transpose) { RUN_BLOCK(S, true); } else { RUN_BLOCK(S, false); }
    switch (s) {
        case 4: DISPATCH(4); break;
        case 8: DISPATCH(8); break;
        case 16: DISPATCH(16); break;
    }
    #undef DISPATCH
    #undef RUN_BLOCK
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {first, second};
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("apply_block", &apply_block, "Causal rank-k Cholesky operator and adjoint",
          pybind11::arg("p"), pybind11::arg("w"), pybind11::arg("u"), pybind11::arg("rhs"),
          pybind11::arg("transpose"), pybind11::arg("cache") = pybind11::none());
}
