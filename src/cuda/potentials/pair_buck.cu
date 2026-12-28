/// @file cuda/potentials/pair_buck.cu
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/potentials/pair_buck.cuh"
#include "internal/cluster_tile.cuh"

namespace ATV::cuda
{

struct PairBuck::State
{
    internal::ClusterTileEngine<tile::Radial<potentials::internal::BuckKernel>> tiles;
    tile::Radial<potentials::internal::BuckKernel> term{};
};

PairBuck::PairBuck(double A, double rho, double C, double cutoff) : Pair(cutoff), state_(std::make_unique<State>())
{
    state_->term = {{A, rho, C, cutoff}};
}

PairBuck::~PairBuck() = default;
PairBuck::PairBuck(PairBuck&&) noexcept = default;
PairBuck& PairBuck::operator=(PairBuck&&) noexcept = default;

void PairBuck::build(const BuildContext& ctx) { state_->tiles.build(ctx, state_->term, 0); }

void PairBuck::destroy(const DestroyContext& /*ctx*/) { state_->tiles.destroy(); }

void PairBuck::compute(const LaunchContext& ctx)
{
    state_->tiles.compute(ctx, static_cast<force_t>(pair_cutoff()) * static_cast<force_t>(pair_cutoff()));
}

} // namespace ATV::cuda
