/// @brief Ordered charge reduction over the owned rows.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/device/compat/thrust/copy.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/observe/electrode_charge.cuh"
#include <algorithm>
#ifndef ATV_GPU_HIP
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#endif

namespace ATV::cuda {
namespace {
__global__ void collect(int n, const int* types, const force_t* charges,
                        const double* precise, const int2* lookup, int count,
                        double* totals) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int type = types[i];
    int lo = 0, hi = count;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (lookup[mid].x < type)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo == count || lookup[lo].x != type)
        return;
    const int e = lookup[lo].y;
    const double q = precise ? precise[i] : charges[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace cg = cooperative_groups;
    auto group = cg::labeled_partition(cg::coalesced_threads(), e);
    const double sum = cg::reduce(group, q, cg::plus<double>());
    if (group.thread_rank() == 0)
        atomicAdd(totals + e, sum);
#else
    atomicAdd(totals + e, q);
#endif
}
} // namespace

ElectrodeChargeObserver::ElectrodeChargeObserver(std::vector<int> types)
    : types_(std::move(types)), totals_(types_.size()) {
    if (types_.empty())
        throw std::invalid_argument(
            "ElectrodeChargeObserver needs at least one electrode type");
    auto sorted = types_;
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
        throw std::invalid_argument(
            "ElectrodeChargeObserver requires distinct electrode types");
}

void ElectrodeChargeObserver::build(const BuildContext& ctx) {
    if (ctx.frame.n_local() && !ctx.frame.atoms.type)
        throw std::invalid_argument(
            std::string("cuda::ElectrodeChargeObserver requires atom types. ")
            + atom_field_how_to("type"));

    std::vector<int2> entries;
    for (int i = 0; i < static_cast<int>(types_.size()); ++i)
        entries.push_back({types_[i], i});
    std::sort(entries.begin(), entries.end(),
              [](int2 a, int2 b) { return a.x < b.x; });
    lookup_.assign(entries.begin(), entries.end());
    sums_.assign(totals_.begin(), totals_.end());
}

void ElectrodeChargeObserver::setup_output(const LaunchContext& ctx) {
    // Only the fixed-charge Python plan lends its converted host input.
    // Share one FP64 column with the other observers and Frame writeback.
    auto& result = ctx.frame.atoms.charge_result;
    if (!fixed_input_ || ctx.runtime.md.dynamic_charges
        || (result && result != fixed_.data().get()))
        return;
    fixed_.resize(ctx.frame.n_local());
    thrust::copy_n(fixed_input_, fixed_.size(), fixed_.begin());
    result = fixed_.data().get();
}

void ElectrodeChargeObserver::launch(const LaunchContext& ctx) {
    if (ctx.initializing_forces)
        return;
    const auto& a = ctx.frame.atoms;
    const int n = ctx.frame.n_local();
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto* out = sums_.data().get();
    ATV_CUDA_CHECK(
        cudaMemsetAsync(out, 0, sums_.size() * sizeof(double), stream));
    collect<<<grid_size(n), kDefaultBlock, 0, stream>>>(
        n, a.type, a.charge, a.charge_result, lookup_.data().get(),
        static_cast<int>(types_.size()), out);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void ElectrodeChargeObserver::on_retrieve(const BuildContext&) {
    ATV_CUDA_CHECK(cudaMemcpy(totals_.data(), sums_.data().get(),
                              totals_.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
}

void ElectrodeChargeObserver::destroy(const DestroyContext& ctx) {
    if (ctx.frame.atoms.charge_result == fixed_.data().get())
        ctx.frame.atoms.charge_result = nullptr;
    decltype(fixed_){}.swap(fixed_);
    decltype(sums_){}.swap(sums_);
    decltype(lookup_){}.swap(lookup_);
}
} // namespace ATV::cuda
