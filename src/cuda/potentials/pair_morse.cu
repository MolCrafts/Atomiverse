/// @file cuda/potentials/pair_morse.cu
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/potentials/pair_morse.cuh"
#include "internal/cluster_tile.cuh"
#include <cmath>
#include <stdexcept>

namespace ATV::cuda {

struct PairMorse::State {
    internal::ClusterTileEngine<tile::Radial<potentials::internal::MorseKernel>>
        tiles;
    tile::Radial<potentials::internal::MorseKernel> term{};
};

PairMorse::PairMorse(double D, double alpha, double r0, double cutoff)
    : Pair(cutoff), state_(std::make_unique<State>()) {
    if (!(cutoff > 0.0))
        throw std::invalid_argument("PairMorse: cutoff must be > 0");
    const double xc = std::exp(-alpha * (cutoff - r0));
    state_->term = {{D, alpha, r0, D * (1 - xc) * (1 - xc)}};
}

PairMorse::~PairMorse() = default;
PairMorse::PairMorse(PairMorse&&) noexcept = default;
PairMorse& PairMorse::operator=(PairMorse&&) noexcept = default;

void PairMorse::build(const BuildContext& ctx) {
    state_->tiles.build(ctx, state_->term, 0);
}

void PairMorse::destroy(const DestroyContext&) { state_->tiles.destroy(); }

void PairMorse::compute(const LaunchContext& ctx) {
    state_->tiles.compute(ctx, force_t(cutoff_) * force_t(cutoff_));
}

} // namespace ATV::cuda
