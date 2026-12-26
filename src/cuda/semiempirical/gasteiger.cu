#include <atomiverse/cuda/device/error.cuh>
#include <atomiverse/cuda/semiempirical/internal/gasteiger.cuh>
#include <cooperative_groups.h>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <limits>
#include <map>
#include <stdexcept>

#include "atomiverse/core/semiempirical/internal/gasteiger.h"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/semiempirical/gasteiger.cuh"

namespace ATV::cuda::semiempirical {

namespace {

__constant__ ATV::semiempirical::internal::GasTable parameters =
    ATV::semiempirical::internal::gas;
constexpr int threads = 128;

using Key = unsigned long long;
enum Error { disconnected = 1, duplicate, endpoint, type_id };

template <class Id>
__global__ void initialize_graph(unsigned n, const Id* ids,
                                 unsigned char* types, unsigned* parent,
                                 int* error) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    parent[i] = i;
    if (static_cast<unsigned>(ids[i])
        >= sizeof(parameters.rows) / sizeof(parameters.rows[0]))
        atomicMax(error, type_id);
    else
        types[i] = ids[i];
}

// Always link the higher root downwards. A concurrent link can invalidate
// a root, in which case retry from its new parent. Cycles are impossible.
__device__ unsigned root(unsigned* parent, unsigned i) {
    for (;;) {
        const unsigned next = atomicAdd(parent + i, 0u);
        if (next == i)
            return i;
        const unsigned grandparent = atomicAdd(parent + next, 0u);
        atomicMin(parent + i, grandparent);
        i = grandparent;
    }
}

template <class Index>
__global__ void connect(unsigned n, std::size_t m, const Index* first,
                        const Index* second, Key* keys, unsigned* parent,
                        int* error) {
    const auto k = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= m)
        return;
    if (static_cast<std::size_t>(first[k]) >= n
        || static_cast<std::size_t>(second[k]) >= n || first[k] == second[k]) {
        atomicMax(error, endpoint);
        keys[2 * k] = keys[2 * k + 1] = 0;
        return;
    }
    unsigned a = first[k], b = second[k];
    keys[2 * k] = (Key(a) << 32) | b;
    keys[2 * k + 1] = (Key(b) << 32) | a;
    for (;;) {
        a = root(parent, a);
        b = root(parent, b);
        if (a == b)
            return;
        const unsigned hi = max(a, b);
        if (atomicCAS(parent + hi, hi, min(a, b)) == hi)
            return;
    }
}

__global__ void unpack(unsigned n, std::size_t count, const Key* sorted,
                       const unsigned* parent, std::size_t* offsets,
                       std::size_t* neighbors, int* error) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    // Zero must be the only remaining root, including isolated vertices.
    if (i && i < n && parent[i] == i)
        atomicMax(error, disconnected);
    if (i == 0)
        offsets[n] = count;
    if (i >= count)
        return;
    const Key key = sorted[i];
    if (i && key == sorted[i - 1])
        atomicMax(error, duplicate);
    if (!i || key >> 32 != sorted[i - 1] >> 32)
        offsets[key >> 32] = i;
    neighbors[i] = static_cast<unsigned>(key);
}

struct GraphScratch {
    thrust::device_vector<unsigned> parent;
    thrust::device_vector<int> status;
    thrust::device_vector<Key> keys, sorted;
    thrust::device_vector<unsigned char> temp;
};

template <class Id, class Index>
void prepare(cudaStream_t stream, std::size_t n, const Id* ids, std::size_t m,
             const Index* first, const Index* second,
             thrust::device_vector<unsigned char>& types,
             thrust::device_vector<std::size_t>& offsets,
             thrust::device_vector<std::size_t>& neighbors,
             GraphScratch& scratch) {
    if (!n || !m)
        throw std::invalid_argument(
            "Gasteiger requires atoms and explicit bonds");
    if (n > std::numeric_limits<unsigned>::max()
        || m > std::numeric_limits<int>::max() / 2)
        throw std::length_error("Gasteiger graph exceeds CUDA index range");

    types.resize(n);
    offsets.resize(n + 1);
    neighbors.resize(2 * m);
    auto& [parent, status, keys, sorted, temp] = scratch;
    parent.resize(n);
    status.resize(1);
    keys.resize(2 * m);
    sorted.resize(2 * m);
    auto* error = status.data().get();
    ATV_CUDA_CHECK(cudaMemsetAsync(error, 0, sizeof(int), stream));
    const int count = 2 * m;
    std::size_t bytes = 0;
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
        nullptr, bytes, keys.data().get(), sorted.data().get(), count, 0, 64,
        stream));
    temp.resize(bytes);
    initialize_graph<<<(n + threads - 1) / threads, threads, 0, stream>>>(
        n, ids, types.data().get(), parent.data().get(), error);
    connect<<<(m + threads - 1) / threads, threads, 0, stream>>>(
        n, m, first, second, keys.data().get(), parent.data().get(), error);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
        temp.data().get(), bytes, keys.data().get(), sorted.data().get(), count,
        0, 64, stream));
    unpack<<<(std::max(n, 2 * m) + threads - 1) / threads, threads, 0,
             stream>>>(n, count, sorted.data().get(), parent.data().get(),
                       offsets.data().get(), neighbors.data().get(), error);
    ATV_CUDA_CHECK(cudaGetLastError());
    int result;
    ATV_CUDA_CHECK(cudaMemcpyAsync(&result, error, sizeof(result),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    switch (result) {
    case type_id:
        throw std::invalid_argument("Invalid GAS type_id");
    case endpoint:
        throw std::invalid_argument("Invalid GAS bond endpoint");
    case duplicate:
        throw std::invalid_argument("Duplicate GAS bond");
    case disconnected:
        throw std::invalid_argument("Gasteiger requires one connected graph");
    }
}

__device__ double electronegativity(unsigned char type, double q) {
    const auto& row = parameters.rows[type];
    // Keep the CPU polynomial's rounding, including its exact-zero guard.
    const double value = __dadd_rn(__dadd_rn(row.a, __dmul_rn(row.b, q)),
                                   __dmul_rn(__dmul_rn(row.c, q), q));
    return value == 0.0 ? 1e-10 : value;
}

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
    double* next_chi = chi + n;
    double* sums = next_chi + n;
    if (rank < 3)
        sums[rank] = 0;
    for (auto i = rank; i < n; i += stride) {
        q[i] = parameters.rows[types[i]].seed;
        chi[i] = electronegativity(types[i], q[i]);
    }
    grid.sync();

    // Each row writes the next frozen field while gathering from the
    // current one. Rotate three RMS slots so accumulation, reading the
    // last verdict and clearing a retired sum never share a slot.
    double damping = 0.5;
    for (int sweep = 0; sweep < 500; ++sweep, damping *= 0.5) {
        if (rank == 0)
            sums[(sweep + 1) % 3] = 0;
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
            next_chi[i] = electronegativity(types[i], next);
            squared += (next - previous) * (next - previous);
        }
        const double partial = Reduction(reduction).Sum(squared);
        if (threadIdx.x == 0)
            atomicAdd(sums + sweep % 3, partial);
        grid.sync();
        if (sqrt(sums[sweep % 3] / n) <= 1e-5)
            break;
        auto* old = chi;
        chi = next_chi;
        next_chi = old;
    }
    for (auto i = rank; i < n; i += stride) {
        const double charge = q[i] * charge_scale;
        output[i] = charge;
        if constexpr (std::is_same_v<Output, float>)
            workspace[i] = charge;
    }
}

// All blocks must be resident together for the grid barriers per sweep.
template <class Output>
int resident_blocks(std::size_t n) {
    int device, sms, per_sm, cooperative;
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    ATV_CUDA_CHECK(cudaDeviceGetAttribute(
        &cooperative, cudaDevAttrCooperativeLaunch, device));
    if (!cooperative)
        throw std::runtime_error(
            "CUDA Gasteiger requires cooperative launch support");
    ATV_CUDA_CHECK(
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    ATV_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_sm, peoe<Output>, threads, 0));
    if (!per_sm)
        throw std::runtime_error(
            "No resident CUDA blocks available for Gasteiger");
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
    GraphScratch scratch;
    prepare(static_cast<cudaStream_t>(ctx.runtime.stream), n, f.atoms.type,
            f.n_bonds(), f.bonds.atomi, f.bonds.atomj, types_, offsets_,
            neighbors_, scratch);
    // The force column rounds to FP32 in mixed and single modes. Retain
    // unrounded charges for retrieval, reusing q after the final sweep.
    constexpr bool narrow = std::is_same_v<force_t, float>;
    blocks_ = resident_blocks<force_t>(n);
    scratch_.resize(3 * n + 3);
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

    if (first.size() != second.size())
        throw std::invalid_argument(
            "Gasteiger requires atoms and explicit bonds");
    std::vector<unsigned char> ids;
    ids.reserve(n);
    for (const auto& label : labels)
        ids.push_back(ATV::semiempirical::internal::gas_type(label));
    // Each call retrieves its result before returning. Reuse capacity on
    // that host thread and device only, never molecule data or verdicts.
    struct Workspace {
        GraphScratch graph;
        thrust::device_vector<unsigned char> input, types;
        thrust::device_vector<std::size_t> a, b, starts, edges;
        thrust::device_vector<double> work;
    };
    int device;
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    thread_local std::map<int, Workspace> workspaces;
    auto& [graph, input, types, a, b, starts, edges, work] = workspaces[device];
    input = ids;
    a = first;
    b = second;
    prepare(nullptr, n, input.data().get(), first.size(), a.data().get(),
            b.data().get(), types, starts, edges, graph);
    work.resize(3 * n + 3);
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
