#pragma once
#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "scf_control.cuh"

namespace ATV::cuda::gpw::internal {
namespace {

// Workspace layout: circular Gram, bordered LU, rhs/coefficients, cursor.
// Matrix strides below count doubles (two per complex entry).
size_t pulay_bytes(size_t depth) {
    return sizeof(double) * (depth * depth + (depth + 1) * (depth + 2))
           + sizeof(History);
}

__global__ void next_slot(History* ring, int depth, const ScfControl* control) {
    if (control && !control->updating())
        return;
    if (control && control->reset)
        *ring = {};
    ring->latest = (ring->start + ring->count) % depth;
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

// Only the newest row/column changes. Each block reduces one active
// dot product. For complex input the interleaved dot equals Re(e_i† e_j).
__global__ void gram_row(const History* ring, const ScfControl* control,
                         const double* history, int length, size_t stride,
                         double* gram, int depth, double weight, bool add) {
    if ((control && !control->updating()) || blockIdx.x >= ring->count)
        return;
    const int i = ring->latest, j = (ring->start + blockIdx.x) % depth;
    double sum = 0;
    for (int k = threadIdx.x; k < length; k += blockDim.x)
        sum += history[i * stride + k] * history[j * stride + k];
    using Reduction = cub::BlockReduce<double, 256>;
    __shared__ typename Reduction::TempStorage temp;
    sum = Reduction(temp).Sum(sum);
    if (!threadIdx.x) {
        double value = weight * sum;
        if (add)
            value += gram[i * depth + j];
        gram[i * depth + j] = gram[j * depth + i] = value;
    }
}

// Match cpu/linalg/pulay.h: unscaled bordered solve with partial pivoting.
// A single lane owns this small, variable-order system. Leave H untouched
// on a singular pivot or nonfinite coefficient.
__global__ void solve_border(History* ring, const ScfControl* control,
                             double* gram, int depth, double* rhs,
                             double pivot_floor, double relative_floor) {
    if (control && !control->updating())
        return;
    ring->valid = false;
    const int m = ring->count, n = m + 1;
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
        // Compare the reduced pivot with the original residual column.
        // The unit constraint has a different scale and is not a residual.
        double floor = pivot_floor;
        if (relative_floor && k < m) {
            const int slot = (ring->start + k) % depth;
            for (int i = 0; i < m; ++i)
                floor = fmax(
                    floor,
                    relative_floor
                        * fabs(
                            gram[((ring->start + i) % depth) * depth + slot]));
        }
        if (a[p * n + k] == 0 || fabs(a[p * n + k]) < floor)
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
        next_slot<<<1, 1, 0, stream>>>(ring, depth, control);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    void push(const double* h, double* hh, int nh, size_t sh, const double* e,
              double* eh, int ne, size_t se, double weight, bool add) const {
        push_column<<<(nh + 255) / 256, 256, 0, stream>>>(ring, control, h, hh,
                                                          nh, sh);
        push_column<<<(ne + 255) / 256, 256, 0, stream>>>(ring, control, e, eh,
                                                          ne, se);
        gram_row<<<depth, 256, 0, stream>>>(ring, control, eh, ne, se, gram,
                                            depth, weight, add);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    void solve(double pivot_floor, double relative_floor = 0) const {
        solve_border<<<1, 1, 0, stream>>>(ring, control, gram, depth, rhs,
                                          pivot_floor, relative_floor);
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
