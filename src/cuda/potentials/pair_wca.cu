/// @file cuda/potentials/pair_wca.cu
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/potentials/pair_wca.cuh"
#include "internal/cluster_tile.cuh"
#include <cmath>
#include <stdexcept>

namespace ATV::cuda
{

struct PairWCA::State
{
    internal::ClusterTileEngine<tile::LJ> tiles;
    tile::LJ term{};
};

PairWCA::PairWCA(double epsilon, double sigma)
    : Pair(std::pow(2.0, 1.0 / 6.0) * sigma), state_(std::make_unique<State>())
{
    if (!(epsilon > 0.0) || !(sigma > 0.0))
        throw std::invalid_argument("PairWCA: epsilon and sigma must be > 0");
    state_->term = {{epsilon, sigma * sigma, pair_cutoff() * pair_cutoff(), -epsilon}};
}

PairWCA::~PairWCA() = default;
PairWCA::PairWCA(PairWCA&&) noexcept = default;
PairWCA& PairWCA::operator=(PairWCA&&) noexcept = default;

void PairWCA::build(const BuildContext& ctx) { state_->tiles.build(ctx, state_->term, 0); }

void PairWCA::destroy(const DestroyContext& /*ctx*/) { state_->tiles.destroy(); }

void PairWCA::compute(const LaunchContext& ctx)
{
    state_->tiles.compute(ctx, static_cast<force_t>(pair_cutoff()) * static_cast<force_t>(pair_cutoff()));
}

} // namespace ATV::cuda
