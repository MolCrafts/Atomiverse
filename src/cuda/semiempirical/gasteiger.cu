#include <algorithm>
#include <atomiverse/cuda/device/error.cuh>
#include <atomiverse/cuda/semiempirical/internal/gasteiger.cuh>
#include <cub/block/block_reduce.cuh>
#include <numeric>
#include <stdexcept>
#include <thrust/device_vector.h>

namespace ATV::cuda::semiempirical::internal {
namespace {
struct GasRow {
    char name[5];
    double a, b, c, divisor, seed;
};

// Gasteiger–Marsili parameters from AmberTools 26.0 GASPARM.DAT.
// Keep the lookup and the immutable device data in the same order.
struct GasTable {
    GasRow rows[37];
};
constexpr GasTable gas = {{
    {"h", 7.17, 6.24, -0.56, 20.02, 0.00},
    {"c1", 10.39, 9.45, 0.73, 20.57, 0.00},
    {"c2", 8.79, 9.32, 1.51, 19.62, 0.00},
    {"c3", 7.98, 9.18, 1.88, 19.04, 0.00},
    {"cg", 8.79, 9.32, 1.51, 19.62, 0.04},
    {"n1", 15.68, 11.70, -0.27, 27.11, 0.00},
    {"n2", 12.87, 11.15, 0.85, 24.87, 0.00},
    {"n3", 11.54, 10.82, 1.36, 23.72, 0.00},
    {"na", 12.32, 11.20, 1.34, 24.86, 0.00},
    {"na+", 12.32, 11.20, 1.34, 24.86, 1.00},
    {"ng", 12.32, 11.20, 1.34, 24.86, 0.32},
    {"n4", 0.00, 11.86, 11.86, 23.72, 1.00},
    {"o2", 17.07, 13.79, 0.47, 31.33, 0.00},
    {"o3", 14.18, 12.92, 1.39, 28.49, 0.00},
    {"o-1", 17.07, 13.79, 0.47, 31.33, -1.00},
    {"o-2", 17.07, 13.79, 0.47, 31.33, -0.50},
    {"os", 17.07, 13.79, 0.47, 31.33, -1.00},
    {"op#", 17.07, 13.79, 0.47, 31.33, -1.00},
    {"op", 17.07, 13.79, 0.47, 31.33, -0.50},
    {"op=", 17.07, 13.79, 0.47, 31.33, -0.67},
    {"s", 10.14, 9.13, 1.38, 20.65, 0.00},
    {"s2", 10.88, 9.485, 1.325, 21.69, 0.00},
    {"s-1", 10.88, 9.485, 1.325, 21.69, -1.00},
    {"s3", 10.14, 9.13, 1.38, 20.65, 0.00},
    {"so", 10.14, 9.13, 1.38, 20.65, 1.00},
    {"so1", 12.00, 10.805, 1.195, 24.00, 1.00},
    {"so2", 12.00, 10.805, 1.195, 24.00, 2.00},
    {"so3", 12.00, 10.805, 1.195, 24.00, 3.00},
    {"so4", 12.00, 10.805, 1.195, 24.00, 4.00},
    {"f", 14.66, 13.85, 2.31, 30.82, 0.00},
    {"cl", 11.00, 9.69, 1.35, 22.04, 0.00},
    {"br", 10.08, 8.47, 1.16, 19.71, 0.00},
    {"i", 9.90, 7.96, 0.96, 18.82, 0.00},
    {"p#", 8.90, 8.24, 0.96, 18.10, 1.00},
    {"p=", 8.90, 8.24, 0.96, 18.10, 0.01},
    {"pn", 8.90, 8.24, 0.96, 18.10, 0.00},
    {"p", 8.90, 8.24, 0.96, 18.10, 0.00},
}};
__constant__ GasTable parameters = gas;
constexpr int threads = 128;

__global__ void peoe(std::size_t n, const unsigned char* types,
                     const std::size_t* offsets, const std::size_t* neighbors,
                     double* output, bool local) {
    using Reduction = cub::BlockReduce<double, threads>;
    __shared__ Reduction::TempStorage reduction;
    __shared__ bool done;
    extern __shared__ double scratch[];
    double* q = local ? scratch : output;
    double* chi = q + n;
    for (std::size_t i = threadIdx.x; i < n; i += threads)
        q[i] = parameters.rows[types[i]].seed;

    double damping = 0.5;
    for (int sweep = 0; sweep < 500; ++sweep, damping *= 0.5) {
        for (std::size_t i = threadIdx.x; i < n; i += threads) {
            const auto& row = parameters.rows[types[i]];
            // Keep the CPU polynomial's rounding, including its exact-zero guard.
            const double value =
                __dadd_rn(__dadd_rn(row.a, __dmul_rn(row.b, q[i])),
                          __dmul_rn(__dmul_rn(row.c, q[i]), q[i]));
            chi[i] = value == 0.0 ? 1e-10 : value;
        }
        __syncthreads();

        double squared = 0;
        for (std::size_t i = threadIdx.x; i < n; i += threads) {
            const double previous = q[i];
            double next = previous;
            for (auto k = offsets[i]; k < offsets[i + 1]; ++k) {
                const auto j = neighbors[k];
                const auto donor = chi[i] <= chi[j] ? i : j;
                next =
                    __dadd_rn(next, (chi[j] - chi[i])
                                        / parameters.rows[types[donor]].divisor
                                        * damping);
            }
            q[i] = next;
            squared += (next - previous) * (next - previous);
        }
        const double sum = Reduction(reduction).Sum(squared);
        if (threadIdx.x == 0)
            done = sqrt(sum / n) <= 1e-5;
        __syncthreads();
        if (done)
            break;
    }
    if (local)
        for (std::size_t i = threadIdx.x; i < n; i += threads)
            output[i] = q[i];
}
} // namespace

std::vector<double> equalize(const std::vector<std::string>& labels,
                             const std::vector<std::size_t>& first,
                             const std::vector<std::size_t>& second) {
    const auto n = labels.size();
    if (n == 0 || first.size() != second.size())
        throw std::invalid_argument("Invalid GAS graph dimensions");
    std::vector<unsigned char> types(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto* row =
            std::find_if(std::begin(gas.rows), std::end(gas.rows),
                         [&](const GasRow& r) { return labels[i] == r.name; });
        if (row == std::end(gas.rows))
            throw std::invalid_argument("No GAS parameters for atom type "
                                        + labels[i]);
        types[i] = static_cast<unsigned char>(row - gas.rows);
    }

    // Stable scatter retains molpy bond order within each gather row.
    std::vector<std::size_t> offsets(n + 1), neighbors(2 * first.size());
    for (std::size_t k = 0; k < first.size(); ++k) {
        if (first[k] >= n || second[k] >= n)
            throw std::invalid_argument("GAS bond endpoint outside atom table");
        ++offsets[first[k] + 1];
        ++offsets[second[k] + 1];
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto cursor = offsets;
    for (std::size_t k = 0; k < first.size(); ++k) {
        neighbors[cursor[first[k]]++] = second[k];
        neighbors[cursor[second[k]]++] = first[k];
    }

    const bool local = n <= 2048; // Up to 32 KiB of dynamic shared memory.
    thrust::device_vector<unsigned char> ids(types);
    thrust::device_vector<std::size_t> starts(offsets), edges(neighbors);
    thrust::device_vector<double> work(local ? n : 2 * n);
    peoe<<<1, threads, local ? 2 * n * sizeof(double) : 0>>>(
        n, ids.data().get(), starts.data().get(), edges.data().get(),
        work.data().get(), local);
    ATV_CUDA_CHECK(cudaGetLastError());
    std::vector<double> result(n);
    ATV_CUDA_CHECK(cudaMemcpy(result.data(), work.data().get(),
                              n * sizeof(double), cudaMemcpyDeviceToHost));
    return result;
}
} // namespace ATV::cuda::semiempirical::internal
