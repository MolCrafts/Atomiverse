/// @brief Ordered charge reduction over the owned rows.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/observe/internal/electrode_history.h"
#include "atomiverse/cuda/device/compat/thrust/copy.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/observe/electrode_charge.cuh"
#include <algorithm>
#include <climits>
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

__global__ void record(internal::ElectrodeCapture* run, const long long* clock,
                       BigInt stride, const double* sums, std::size_t groups) {
    const BigInt step = *clock;
    if (step % stride)
        return;
    const std::size_t row = step / stride - run->first;
    if (row >= run->capacity) {
        if (!blockIdx.x && !threadIdx.x)
            run->completed = row + 1;
        return;
    }
    const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        run->labels[row] = step;
        run->completed = row + 1;
    }
    for (auto g = i; g < groups; g += gridDim.x * blockDim.x)
        run->values[row * groups + g] = sums[g];
}
} // namespace

ElectrodeChargeObserver::ElectrodeChargeObserver(std::vector<int> types,
                                                 BigInt capture_every)
    : every_(capture_every), types_(std::move(types)), totals_(types_.size()) {
    if (every_ < 0)
        throw std::invalid_argument("capture_every must be nonnegative");
    if (types_.size() > INT_MAX - kDefaultBlock)
        throw std::length_error("too many electrode types");
    if (types_.empty())
        throw std::invalid_argument(
            "ElectrodeChargeObserver needs at least one electrode type");
    auto sorted = types_;
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
        throw std::invalid_argument(
            "ElectrodeChargeObserver requires distinct electrode types");
}

void ElectrodeChargeObserver::prepare(BigInt steps, bool continued) {
    const auto limit = ATV::internal::reserve_electrode_history(
        steps_, charges_, totals_.size(), every_, steps, continued);
    budget_ = limit - steps_.size();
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
    if (every_) {
        // Graphs retain only the stable descriptor address across runs.
        capture_.resize(1);
        labels_.resize(budget_);
        values_.resize(budget_ * types_.size());
        const BigInt first = ctx.step / every_ + (ctx.step % every_ != 0);
        capture_[0] = internal::ElectrodeCapture{
            labels_.data().get(), values_.data().get(), first, budget_, 0};
    }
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
    if (n)
        collect<<<grid_size(n), kDefaultBlock, 0, stream>>>(
            n, a.type, a.charge, a.charge_result, lookup_.data().get(),
            static_cast<int>(types_.size()), out);
    ATV_CUDA_CHECK(cudaGetLastError());
    if (every_) {
        record<<<grid_size(static_cast<int>(types_.size())), kDefaultBlock, 0,
                 stream>>>(capture_.data().get(), ctx.runtime.device_step,
                           every_, out, types_.size());
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}

void ElectrodeChargeObserver::on_retrieve(const BuildContext&) {
    ATV_CUDA_CHECK(cudaMemcpy(totals_.data(), sums_.data().get(),
                              totals_.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
    if (capture_.empty())
        return;
    const internal::ElectrodeCapture run = capture_[0];
    if (run.completed > run.capacity)
        throw std::length_error(
            "call ElectrodeChargeObserver::prepare before MD.run");
    if (!run.completed)
        return;
    const auto offset = steps_.size();
    steps_.resize(offset + run.completed);
    charges_.resize(steps_.size() * types_.size());
    ATV_CUDA_CHECK(cudaMemcpy(steps_.data() + offset, run.labels,
                              run.completed * sizeof(BigInt),
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(charges_.data() + offset * types_.size(),
                              run.values,
                              run.completed * types_.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
}

void ElectrodeChargeObserver::destroy(const DestroyContext& ctx) {
    if (ctx.frame.atoms.charge_result == fixed_.data().get())
        ctx.frame.atoms.charge_result = nullptr;
    decltype(capture_){}.swap(capture_);
    decltype(labels_){}.swap(labels_);
    decltype(values_){}.swap(values_);
    decltype(fixed_){}.swap(fixed_);
    decltype(sums_){}.swap(sums_);
    decltype(lookup_){}.swap(lookup_);
}
} // namespace ATV::cuda
