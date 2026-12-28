/// @file cuda/potentials/pair_yukawa.cu
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/potentials/pair_yukawa.cuh"
#include "internal/cluster_tile.cuh"

namespace ATV::cuda
{

struct PairYukawa::State
{
    internal::ClusterTileEngine<tile::Radial<potentials::internal::YukawaKernel>> tiles;
    tile::Radial<potentials::internal::YukawaKernel> term{};
};

PairYukawa::PairYukawa(double A, double kappa, double cutoff) : Pair(cutoff), state_(std::make_unique<State>())
{
    state_->term = {{A, kappa, cutoff}};
}

PairYukawa::~PairYukawa() = default;
PairYukawa::PairYukawa(PairYukawa&&) noexcept = default;
PairYukawa& PairYukawa::operator=(PairYukawa&&) noexcept = default;

void PairYukawa::build(const BuildContext& ctx) { state_->tiles.build(ctx, state_->term, 0); }

void PairYukawa::destroy(const DestroyContext& /*ctx*/) { state_->tiles.destroy(); }

void PairYukawa::compute(const LaunchContext& ctx)
{
    state_->tiles.compute(ctx, static_cast<force_t>(pair_cutoff()) * static_cast<force_t>(pair_cutoff()));
}

} // namespace ATV::cuda
