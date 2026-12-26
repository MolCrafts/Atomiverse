#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/electrodes/charging_work.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include <set>
#include <stdexcept>

namespace ATV::cuda::electrodes {
namespace {
struct Applied {
    int type;
    double psi;
};
__global__ void work(Frame::Atoms a, int n, const Applied* groups, int count,
                     double* last, EnergyTerm sink) {
    using Reduce = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Reduce::TempStorage tmp;
    double local = 0;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        for (int g = 0; g < count; ++g)
            if (a.type[i] == groups[g].type) {
                local -= groups[g].psi * a.charge[i];
                break;
            }
    double sum = Reduce(tmp).Sum(local);
    if (!threadIdx.x) {
        atomicAdd(last, sum);
        if (sink)
            sink.add(sum);
    }
}
} // namespace
struct ChargingWork::State {
    Applied* groups = nullptr;
    double* last = nullptr;
    ~State() {
        cudaFree(groups);
        cudaFree(last);
    }
};
ChargingWork::ChargingWork(std::vector<int> types,
                           std::vector<double> potentials)
    : types_(std::move(types)), volts_(std::move(potentials)) {
    if (types_.size() != volts_.size()
        || std::set<int>(types_.begin(), types_.end()).size() != types_.size())
        throw std::invalid_argument(
            "ChargingWork: give one potential per distinct electrode type");
}
ChargingWork::~ChargingWork() = default;
ChargingWork::ChargingWork(ChargingWork&&) noexcept = default;
void ChargingWork::build(const BuildContext& ctx) {
    if (ctx.frame.row_counts
        || (ctx.frame.n_local()
            && (!ctx.frame.atoms.type || !ctx.frame.atoms.charge)))
        throw std::invalid_argument(
            "ChargingWork: provide single-GPU kAtom_type and kAtom_charge");
    state_ = std::make_unique<State>();
    std::vector<Applied> groups;
    for (size_t g = 0; g < types_.size(); ++g)
        groups.push_back(
            {types_[g], ctx.runtime.units.electric_potential(volts_[g])});
    if (!groups.empty()) {
        auto bytes = groups.size() * sizeof(Applied);
        ATV_CUDA_CHECK(device_malloc(&state_->groups, bytes));
        ATV_CUDA_CHECK(cudaMemcpy(state_->groups, groups.data(), bytes,
                                  cudaMemcpyHostToDevice));
    }
    ATV_CUDA_CHECK(device_malloc(&state_->last, sizeof(double)));
}
void ChargingWork::launch(const LaunchContext& ctx) {
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    ATV_CUDA_CHECK(cudaMemsetAsync(state_->last, 0, sizeof(double), stream));
    work<<<grid_size(ctx.frame.n_local()), kDefaultBlock, 0, stream>>>(
        ctx.frame.atoms, ctx.frame.n_local(), state_->groups, types_.size(),
        state_->last,
        energy_term(ctx.frame.scalars, EnergyKind::ChargingWork,
                    ctx.energy_requested));
    ATV_CUDA_CHECK(cudaGetLastError());
}
void ChargingWork::on_retrieve(const BuildContext&) {
    ATV_CUDA_CHECK(cudaMemcpy(&last_, state_->last, sizeof(double),
                              cudaMemcpyDeviceToHost));
}
void ChargingWork::destroy(const DestroyContext&) { state_.reset(); }
} // namespace ATV::cuda::electrodes
