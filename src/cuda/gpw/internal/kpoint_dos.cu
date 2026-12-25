#include "atomiverse/cuda/gpw/internal/kpoint_dos.cuh"

#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/error.cuh"

#include <cmath>
#include <stdexcept>

namespace ATV::cuda::gpw::internal {
namespace {

constexpr int threads = 128;
using Reduce = cub::BlockReduce<double, threads>;

struct Edge {
    double value;
    size_t row;
};

__global__ void extrema(const double* levels, int nk, int stride, int bands,
                        const int* ranks, int alpha, int beta,
                        BandEdges* result) {
    using EdgeReduce = cub::BlockReduce<Edge, threads>;
    __shared__ EdgeReduce::TempStorage scratch;
    const bool valence = blockIdx.x == 0;
    // Maximize the negative conduction energy so both blocks use the
    // same lexicographic reduction, independent of CUB's reduction tree.
    const auto best = [](Edge a, Edge b) {
        return b.value > a.value || (b.value == a.value && b.row < a.row) ? b
                                                                          : a;
    };
    const size_t rows = size_t(nk) * (beta ? 2 : 1);
    Edge edge{-INFINITY, rows};
    for (size_t row = threadIdx.x; row < rows; row += threads) {
        const int band = (row < nk ? alpha : beta) - int(valence);
        if (band >= bands || (ranks && band >= ranks[row % nk]))
            continue;
        const double e = levels[row * stride + band];
        edge = best(edge, Edge{valence ? e : -e, row});
    }
    edge = EdgeReduce(scratch).Reduce(edge, best);
    if (threadIdx.x)
        return;
    const int occupied = edge.row < nk ? alpha : beta;
    if (valence) {
        result->vbm = edge.value;
        result->vbm_k = edge.row % nk;
        result->vbm_band = occupied - 1;
    } else {
        result->cbm = edge.row == rows ? 0 : -edge.value;
        result->cbm_k = edge.row == rows ? -1 : int(edge.row % nk);
        result->cbm_band = edge.row == rows ? -1 : occupied;
    }
}

__global__ void energy_grid(const double* levels, size_t rows, int nk,
                            int stride, int bands, const int* ranks,
                            double sigma, int bins, double lo, double hi,
                            double* energy) {
    __shared__ Reduce::TempStorage scratch;
    __shared__ double first, step;
    if (!(hi > lo)) {
        double low = INFINITY, high = -INFINITY;
        for (size_t row = threadIdx.x; row < rows; row += threads) {
            const int n = ranks ? min(bands, ranks[row % nk]) : bands;
            low = fmin(low, levels[row * stride]);
            high = fmax(high, levels[row * stride + n - 1]);
        }
        lo = Reduce(scratch).Reduce(low, [](double a, double b) {
            return fmin(a, b);
        }) - 4 * sigma;
        __syncthreads();
        hi = Reduce(scratch).Reduce(high, [](double a, double b) {
            return fmax(a, b);
        }) + 4 * sigma;
    }
    if (!threadIdx.x) {
        first = lo;
        step = (hi - lo) / (bins - 1);
    }
    __syncthreads();
    for (size_t i = threadIdx.x; i < bins; i += threads)
        energy[i] = first + step * i;
}

__global__ void broaden(const double* levels, const double* weights, int nk,
                        int stride, int bands, const int* ranks, double pref,
                        double inv, const double* energy, double* dos) {
    __shared__ Reduce::TempStorage scratch;
    const double e = energy[blockIdx.x];
    levels += size_t(blockIdx.y) * nk * stride;
    double sum = 0;
    for (size_t j = threadIdx.x; j < size_t(nk) * bands; j += threads) {
        const auto k = j / bands;
        if (ranks && j % bands >= ranks[k])
            continue;
        const double x = e - levels[k * stride + j % bands];
        sum += weights[k] * pref * exp(-x * x * inv);
    }
    const double result = Reduce(scratch).Sum(sum);
    if (!threadIdx.x)
        dos[size_t(blockIdx.y) * gridDim.x + blockIdx.x] = result;
}

__global__ void integrate(const double* energy, const double* channels,
                          double* total, int bins, const double* cutoff,
                          double* count) {
    __shared__ Reduce::TempStorage scratch;
    if (channels && !blockIdx.x) {
        for (size_t i = threadIdx.x; i < bins; i += threads)
            total[i] = channels[i] + channels[bins + i];
        __syncthreads();
    }
    const auto* curve =
        blockIdx.x ? channels + (blockIdx.x - 1) * size_t(bins) : total;
    const double de = (energy[bins - 1] - energy[0]) / (bins - 1);
    double sum = 0;
    for (size_t i = threadIdx.x; i + 1 < bins; i += threads) {
        if (energy[i] > *cutoff)
            break;
        double width = de, right = curve[i + 1];
        if (energy[i + 1] > *cutoff) {
            width = *cutoff - energy[i];
            right = curve[i]
                    + width / (energy[i + 1] - energy[i]) * (right - curve[i]);
        }
        sum += 0.5 * (curve[i] + right) * width;
    }
    const double result = Reduce(scratch).Sum(sum);
    if (!threadIdx.x)
        count[blockIdx.x] = result;
}
} // namespace

void band_edges(cudaStream_t stream, const double* levels, int nk, int stride,
                int bands, const int* ranks, int alpha, int beta,
                BandEdges* result) {
    if (nk < 1 || stride < bands || alpha < 1 || beta < 0 || alpha > bands
        || beta > bands)
        throw std::invalid_argument(
            "GPW band edges: invalid occupations or shape");
    extrema<<<2, threads, 0, stream>>>(levels, nk, stride, bands, ranks, alpha,
                                       beta, result);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void gaussian_dos(cudaStream_t stream, const double* levels,
                  const double* weights, int spins, int nk, int stride,
                  int bands, const int* ranks, double sigma, int bins,
                  double emin, double emax, const double* cutoff,
                  double* energy, double* channels, double* total,
                  double* count) {
    if ((spins != 1 && spins != 2) || nk < 1 || bands < 1 || bands > stride
        || bins < 2 || !(sigma > 0) || (spins == 2 && !channels))
        throw std::invalid_argument("GPW DOS: invalid spectrum or grid");
    energy_grid<<<1, threads, 0, stream>>>(levels, size_t(spins) * nk, nk,
                                           stride, bands, ranks, sigma, bins,
                                           emin, emax, energy);
    ATV_CUDA_CHECK(cudaGetLastError());
    const double pref =
        (2.0 / spins) / (sqrt(2.0 * 3.14159265358979323846) * sigma);
    broaden<<<dim3(bins, spins), threads, 0, stream>>>(
        levels, weights, nk, stride, bands, ranks, pref,
        1.0 / (2 * sigma * sigma), energy, spins == 1 ? total : channels);
    ATV_CUDA_CHECK(cudaGetLastError());
    integrate<<<spins == 1 ? 1 : 3, threads, 0, stream>>>(
        energy, spins == 1 ? nullptr : channels, total, bins, cutoff, count);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::gpw::internal
