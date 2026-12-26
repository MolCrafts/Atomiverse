#include <atomiverse/cuda/device/error.cuh>
#include <atomiverse/cuda/semiempirical/internal/gasteiger.cuh>
#include <cooperative_groups.h>
#include <cub/block/block_reduce.cuh>
#include <stdexcept>

#include "atomiverse/core/semiempirical/internal/gasteiger.h"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/semiempirical/gasteiger.cuh"

namespace ATV::cuda::semiempirical {
using ATV::semiempirical::internal::GasGraph;
namespace {

__constant__ ATV::semiempirical::internal::GasTable parameters =
    ATV::semiempirical::internal::gas;
constexpr int threads = 128;

template <class Output>
__global__ void peoe(std::size_t n, const unsigned char* types,
                     const std::size_t* offsets, const std::size_t* neighbors,
                     double* workspace, Output* output, double charge_scale) {
    using Reduction = cub::BlockReduce<double, threads>;
    __shared__ Reduction::TempStorage reduction;
    const auto grid = cooperative_groups::this_grid();
    const auto rank = grid.thread_rank();
    const auto stride = grid.size();
    double* q = workspace;
    double* chi = q + n;
    double* sums = chi + n;
    for (auto i = rank; i < n; i += stride)
        q[i] = parameters.rows[types[i]].seed;

    double damping = 0.5;
    for (int sweep = 0; sweep < 500; ++sweep, damping *= 0.5) {
        for (auto i = rank; i < n; i += stride) {
            const auto& row = parameters.rows[types[i]];
            // Keep the CPU polynomial's rounding, including its exact-zero guard.
            const double value =
                __dadd_rn(__dadd_rn(row.a, __dmul_rn(row.b, q[i])),
                          __dmul_rn(__dmul_rn(row.c, q[i]), q[i]));
            chi[i] = value == 0.0 ? 1e-10 : value;
        }
        // Alternate slots so reset cannot race the previous convergence read.
        auto* sum = sums + (sweep & 1);
        if (rank == 0)
            *sum = 0;
        grid.sync();

        double squared = 0;
        for (auto i = rank; i < n; i += stride) {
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
        const double partial = Reduction(reduction).Sum(squared);
        if (threadIdx.x == 0)
            atomicAdd(sum, partial);
        grid.sync();
        if (sqrt(*sum / n) <= 1e-5)
            break;
    }
    for (auto i = rank; i < n; i += stride) {
        const double charge = q[i] * charge_scale;
        output[i] = charge;
        if constexpr (std::is_same_v<Output, float>)
            workspace[i] = charge;
    }
}

// All blocks must be resident together for the two grid barriers per sweep.
template <class Output>
int resident_blocks(std::size_t n) {
    int device, sms, per_sm;
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    ATV_CUDA_CHECK(
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    ATV_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_sm, peoe<Output>, threads, 0));
    return std::min<std::size_t>((n + threads - 1) / threads, sms * per_sm);
}

template <class Output>
void equalize_rows(int blocks, cudaStream_t stream, std::size_t n,
                   const unsigned char* types, const std::size_t* offsets,
                   const std::size_t* neighbors, double* work, Output* output,
                   double scale) {
    void* args[] = {&n, &types, &offsets, &neighbors, &work, &output, &scale};
    ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(peoe<Output>, blocks, threads,
                                               args, 0, stream));
}
} // namespace

void GasteigerCharges::build(const BuildContext& ctx) {
    const auto& f = ctx.frame;
    if (!f.atoms.type || !f.n_bonds())
        throw std::invalid_argument(
            "Gasteiger requires GAS type_id and explicit bonds");
    const auto n = static_cast<std::size_t>(f.n_atoms());
    std::vector<int> ids(n), first(f.n_bonds()), second(f.n_bonds());
    ATV_CUDA_CHECK(cudaMemcpy(ids.data(), f.atoms.type, n * sizeof(int),
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(first.data(), f.bonds.atomi,
                              first.size() * sizeof(int),
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(second.data(), f.bonds.atomj,
                              second.size() * sizeof(int),
                              cudaMemcpyDeviceToHost));
    const GasGraph graph(ids, first, second);
    types_ = graph.types;
    offsets_ = graph.offsets;
    neighbors_ = graph.neighbors;
    // The force column rounds to FP32 in mixed and single modes. Retain
    // unrounded charges for retrieval, reusing q after the final sweep.
    constexpr bool narrow = std::is_same_v<force_t, float>;
    blocks_ = resident_blocks<force_t>(n);
    scratch_.resize(2 * n + 2);
    if constexpr (narrow)
        ctx.frame.atoms.charge_result = scratch_.data().get();
}

void GasteigerCharges::launch(const LaunchContext& ctx) {
    const auto n = types_.size();
    equalize_rows(blocks_, static_cast<cudaStream_t>(ctx.runtime.stream), n,
                  types_.data().get(), offsets_.data().get(),
                  neighbors_.data().get(), scratch_.data().get(),
                  ctx.frame.atoms.charge,
                  ctx.runtime.units.charge_from_electron.scale());
}

void GasteigerCharges::destroy(const DestroyContext& ctx) {
    ctx.frame.atoms.charge_result = nullptr;
    decltype(types_){}.swap(types_);
    decltype(offsets_){}.swap(offsets_);
    decltype(neighbors_){}.swap(neighbors_);
    decltype(scratch_){}.swap(scratch_);
}

namespace internal {
std::vector<double> equalize(const std::vector<std::string>& labels,
                             const std::vector<std::size_t>& first,
                             const std::vector<std::size_t>& second) {
    const auto n = labels.size();

    std::vector<int> ids;
    for (const auto& label : labels)
        ids.push_back(ATV::semiempirical::internal::gas_type(label));
    const GasGraph graph(ids, first, second);
    thrust::device_vector<unsigned char> types(graph.types);
    thrust::device_vector<std::size_t> starts(graph.offsets),
        edges(graph.neighbors);
    thrust::device_vector<double> work(2 * n + 2);
    equalize_rows(resident_blocks<double>(n), nullptr, n, types.data().get(),
                  starts.data().get(), edges.data().get(), work.data().get(),
                  work.data().get(), 1.0);
    std::vector<double> result(n);
    ATV_CUDA_CHECK(cudaMemcpy(result.data(), work.data().get(),
                              n * sizeof(double), cudaMemcpyDeviceToHost));
    return result;
}
} // namespace internal
} // namespace ATV::cuda::semiempirical
