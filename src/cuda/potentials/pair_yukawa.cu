/// @file cuda/potentials/pair_yukawa.cu
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/potentials/pair_yukawa.cuh"
#include "internal/cluster_tile.cuh"
#include <cmath>
#include <stdexcept>

namespace ATV::cuda {

struct PairYukawa::State {
    internal::ClusterTileEngine<
        tile::Radial<potentials::internal::YukawaKernel>>
        tiles;
    tile::Radial<potentials::internal::YukawaKernel> term{};
};

PairYukawa::PairYukawa(double A, double kappa, double cutoff)
    : Pair(cutoff), state_(std::make_unique<State>()) {
    if (!(cutoff > 0.0))
        throw std::invalid_argument("PairYukawa: cutoff must be > 0");
    if (!(kappa >= 0.0))
        throw std::invalid_argument("PairYukawa: kappa must be ≥ 0");
    state_->term = {{A, kappa, A * std::exp(-kappa * cutoff) / cutoff}};
}

PairYukawa::~PairYukawa() = default;
PairYukawa::PairYukawa(PairYukawa&&) noexcept = default;
PairYukawa& PairYukawa::operator=(PairYukawa&&) noexcept = default;

void PairYukawa::build(const BuildContext& ctx) {
    state_->tiles.build(ctx, state_->term, 0);
}

void PairYukawa::destroy(const DestroyContext&) { state_->tiles.destroy(); }

void PairYukawa::compute(const LaunchContext& ctx) {
    state_->tiles.compute(ctx, force_t(cutoff_) * force_t(cutoff_));
}

} // namespace ATV::cuda
