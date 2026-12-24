/// @file cuda/potentials/pair_buck.cu
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/potentials/pair_buck.cuh"
#include "internal/cluster_tile.cuh"
#include <cmath>
#include <stdexcept>

namespace ATV::cuda {

struct PairBuck::State {
    internal::ClusterTileEngine<tile::Radial<potentials::internal::BuckKernel>>
        tiles;
    tile::Radial<potentials::internal::BuckKernel> term{};
};

PairBuck::PairBuck(double A, double rho, double C, double cutoff)
    : Pair(cutoff), state_(std::make_unique<State>()) {
    if (!(cutoff > 0.0))
        throw std::invalid_argument("PairBuck: cutoff must be > 0");
    if (!(rho > 0.0))
        throw std::invalid_argument("PairBuck: rho must be > 0");
    if (!(A >= 0.0))
        throw std::invalid_argument("PairBuck: A must be ≥ 0");
    if (!(C >= 0.0))
        throw std::invalid_argument("PairBuck: C must be ≥ 0");
    const double rc2 = cutoff * cutoff, rc6 = rc2 * rc2 * rc2;
    state_->term = {{A, 1 / rho, C, A * std::exp(-cutoff / rho) - C / rc6}};
}

PairBuck::~PairBuck() = default;
PairBuck::PairBuck(PairBuck&&) noexcept = default;
PairBuck& PairBuck::operator=(PairBuck&&) noexcept = default;

void PairBuck::build(const BuildContext& ctx) {
    state_->tiles.build(ctx, state_->term, 0);
}

void PairBuck::destroy(const DestroyContext&) { state_->tiles.destroy(); }

void PairBuck::compute(const LaunchContext& ctx) {
    state_->tiles.compute(ctx, force_t(cutoff_) * force_t(cutoff_));
}

} // namespace ATV::cuda
