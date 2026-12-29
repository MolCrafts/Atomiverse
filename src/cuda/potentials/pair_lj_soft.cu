/// @file cuda/potentials/pair_lj_soft.cu
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/potentials/pair_lj_soft.cuh"
#include "internal/cluster_tile.cuh"
#include <bit>

namespace ATV::cuda
{

struct PairLJSoft::State
{
    internal::ClusterTileEngine<tile::LJSoft> tiles;
    tile::LJSoft term{};
};

PairLJSoft::PairLJSoft(double epsilon, double sigma, double cutoff, double alpha, double p)
    : Pair(cutoff), p_(p), state_(std::make_unique<State>())
{
    const potentials::internal::LJSoftCoefficients coeffs{epsilon, sigma, cutoff, alpha, p};
    alpha_sigma6_ = coeffs.alpha_sigma6;
    state_->term = {{1, 0, 1},
                    static_cast<force_t>(coeffs.sigma6),
                    static_cast<force_t>(coeffs.eps4),
                    static_cast<force_t>(coeffs.shift)};
}

PairLJSoft::~PairLJSoft() = default;
PairLJSoft::PairLJSoft(PairLJSoft&&) noexcept = default;
PairLJSoft& PairLJSoft::operator=(PairLJSoft&&) noexcept = default;

void PairLJSoft::build(const BuildContext& ctx)
{
    derivative_ = 0;
    state_->tiles.build(ctx, state_->term, 0);
}

void PairLJSoft::destroy(const DestroyContext& /*ctx*/) { state_->tiles.destroy(); }

std::uint64_t PairLJSoft::graph_epoch() const { return std::bit_cast<std::uint64_t>(lambda_); }

void PairLJSoft::on_retrieve(const BuildContext& /*ctx*/) { derivative_ = state_->tiles.derivative(); }

void PairLJSoft::compute(const LaunchContext& ctx)
{
    state_->tiles.set_law({lambda_, alpha_sigma6_, p_});
    state_->tiles.compute(ctx, static_cast<force_t>(pair_cutoff()) * static_cast<force_t>(pair_cutoff()));
}

} // namespace ATV::cuda
