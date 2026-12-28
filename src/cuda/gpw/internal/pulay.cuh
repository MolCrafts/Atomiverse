#pragma once
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "scf_control.cuh"
#include <type_traits>

namespace ATV::cuda::gpw::internal {
namespace {

// Workspace layout: circular Gram, bordered LU, rhs/coefficients, cursor.
// Matrix strides below count doubles (two per complex entry).
size_t pulay_bytes(size_t depth) {
    return sizeof(double) * (depth * depth + (depth + 1) * (depth + 2))
           + sizeof(History);
}

// Real AO and complex k-point residuals share the same maximum norm.
// The caller clears out once before accumulating all active channels.
template <class T>
__global__ void residual_max(const T* err, int n, double* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double v = 0.;
    if (i < n) {
        if constexpr (std::is_same_v<T, double>)
            v = fabs(err[i]);
        else
            v = hypot(err[i].x, err[i].y);
    }
    using Max = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ typename Max::TempStorage tmp;
    v = Max(tmp).Reduce(v, [](double a, double b) { return fmax(a, b); });
    if (!threadIdx.x)
        atomic_max_nonneg(out, fmax(0., v));
}

__global__ void next_slot(History* ring, int depth, const ScfControl* control,
                          double* gram) {
    if (control && !control->updating())
        return;
    if (control && control->reset)
        *ring = {};
    ring->latest = (ring->start + ring->count) % depth;
    for (int j = 0; j < depth; ++j)
        gram[ring->latest * depth + j] = 0.;
    if (ring->count < depth)
        ++ring->count;
    else
        ring->start = (ring->start + 1) % depth;
}

__global__ void push_column(const History* ring, const ScfControl* control,
                            const double* input, double* history, int length,
                            size_t stride) {
    if (control && !control->updating())
        return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < length)
        history[ring->latest * stride + i] = input[i];
}

// Only the newest row/column changes. Blocks tile each active
// dot product. For complex input the interleaved dot equals Re(e_i† e_j).
__global__ void gram_row(const History* ring, const ScfControl* control,
                         const double* history, int length, size_t stride,
                         double* gram, int depth, double weight,
                         double* partial, size_t pitch, size_t step) {
    if ((control && !control->updating()) || blockIdx.y >= ring->count)
        return;
    const int i = ring->latest, j = (ring->start + blockIdx.y) % depth;
    double sum = 0;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    double* row = partial + blockIdx.y * pitch;
    if (k < length)
        sum = step ? row[k * step]
                   : history[i * stride + k] * history[j * stride + k];
    using Reduction = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ typename Reduction::TempStorage temp;
    sum = Reduction(temp).Sum(sum);
    if (!threadIdx.x) {
        if (gridDim.x == 1)
            gram[i * depth + j] += weight * sum;
        else
            row[step ? k * step : blockIdx.x] = sum;
    }
}

// Match cpu/linalg/pulay.h: unscaled bordered solve with partial pivoting.
// A single lane owns this small, variable-order system. Leave H untouched
// on a singular pivot or nonfinite coefficient.
__global__ void solve_border(History* ring, const ScfControl* control,
                             double* gram, int depth, double* rhs,
                             double pivot_floor, double relative_shift) {
    if (control && !control->updating())
        return;
    ring->valid = false;
    const int m = ring->count, n = m + 1;
    // Mirror once after all spin/k contributions to keep B symmetric.
    for (int j = 0; j < m; ++j) {
        const int slot = (ring->start + j) % depth;
        gram[slot * depth + ring->latest] = gram[ring->latest * depth + slot];
    }
    if (m < 2)
        return;
    double* a = gram + depth * depth;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            double v = gram[((ring->start + i) % depth) * depth
                            + (ring->start + j) % depth];
            if (!isfinite(v))
                return;
            a[i * n + j] = v;
        }
        // Shift only the solve copy. History is reused across iterations.
        a[i * n + i] *= 1. + relative_shift;
        a[i * n + m] = a[m * n + i] = -1;
        rhs[i] = 0;
    }
    a[m * n + m] = 0;
    rhs[m] = -1;
    for (int k = 0; k < n; ++k) {
        int p = k;
        for (int i = k + 1; i < n; ++i)
            if (fabs(a[i * n + k]) > fabs(a[p * n + k]))
                p = i;
        if (a[p * n + k] == 0 || fabs(a[p * n + k]) < pivot_floor)
            return;
        if (p != k) {
            for (int j = k; j < n; ++j) {
                double v = a[p * n + j];
                a[p * n + j] = a[k * n + j];
                a[k * n + j] = v;
            }
            double v = rhs[p];
            rhs[p] = rhs[k];
            rhs[k] = v;
        }
        for (int i = k + 1; i < n; ++i) {
            double f = a[i * n + k] / a[k * n + k];
            for (int j = k + 1; j < n; ++j)
                a[i * n + j] -= f * a[k * n + j];
            rhs[i] -= f * rhs[k];
        }
    }
    for (int i = m; i >= 0; --i) {
        for (int j = i + 1; j < n; ++j)
            rhs[i] -= a[i * n + j] * rhs[j];
        rhs[i] /= a[i * n + i];
        if (!isfinite(rhs[i]))
            return;
    }
    ring->valid = true;
}

__global__ void mix_columns(const History* ring, const ScfControl* control,
                            const double* rhs, int depth, const double* hist,
                            double* h, int length, size_t stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= length || (control && !control->updating()) || !ring->valid)
        return;
    double v = 0;
    for (int j = 0; j < ring->count; ++j)
        v += rhs[j] * hist[((ring->start + j) % depth) * stride + i];
    h[i] = v;
}

struct Pulay {
    cudaStream_t stream;
    int depth;
    const ScfControl* control;
    double* gram;
    double* rhs;
    History* ring;
    Pulay(cudaStream_t s, int d, const ScfControl* c, double* work)
        : stream(s), depth(d), control(c), gram(work),
          rhs(work + d * d + (d + 1) * (d + 1)),
          ring(reinterpret_cast<History*>(rhs + d + 1)) {
        next_slot<<<1, 1, 0, stream>>>(ring, depth, control, gram);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    void push(const double* h, double* hh, int nh, size_t sh, const double* e,
              double* eh, int ne, size_t se, double weight) const {
        push_column<<<(nh + 255) / 256, 256, 0, stream>>>(ring, control, h, hh,
                                                          nh, sh);
        push_column<<<(ne + 255) / 256, 256, 0, stream>>>(ring, control, e, eh,
                                                          ne, se);
        // Reduce each history dot product as a tree. Uncompensated atomic
        // sums perturb near-dependent Pulay coefficients enough to obscure
        // small force increments between independent electronic solves.
        auto* partial = reinterpret_cast<double*>(ring + 1);
        const int pitch = grid_size(ne);
        size_t step = 0;
        do {
            const int blocks = grid_size(ne);
            gram_row<<<dim3(blocks, depth), kDefaultBlock, 0, stream>>>(
                ring, control, eh, ne, se, gram, depth, weight, partial, pitch,
                step);
            ne = blocks;
            step = step ? step * kDefaultBlock : 1;
        } while (ne > 1);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    void solve(double pivot_floor, double relative_shift = 0.) const {
        solve_border<<<1, 1, 0, stream>>>(ring, control, gram, depth, rhs,
                                          pivot_floor, relative_shift);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    void mix(double* h, const double* hist, int n, size_t stride) const {
        mix_columns<<<(n + 255) / 256, 256, 0, stream>>>(
            ring, control, rhs, depth, hist, h, n, stride);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
};

} // namespace
} // namespace ATV::cuda::gpw::internal
