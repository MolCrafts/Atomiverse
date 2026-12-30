/// @file cuda/potentials/pair_coul_soft.cu
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/potentials/pair_coul_soft.cuh"
#include "internal/cluster_tile.cuh"
#include <bit>

namespace ATV::cuda
{

struct PairCoulSoft::State
{
    internal::ClusterTileEngine<tile::CoulSoft> tiles;
    force_t inv_rc = 0;
};

PairCoulSoft::PairCoulSoft(double cutoff, double sigma_c, double alpha, double p)
    : Pair(cutoff), p_(p), state_(std::make_unique<State>())
{
    const potentials::internal::CoulSoftCoefficients coeffs{cutoff, sigma_c, alpha, p};
    alpha_sigma6_ = coeffs.alpha_sigma6;
    state_->inv_rc = static_cast<force_t>(coeffs.inv_rc);
}

PairCoulSoft::~PairCoulSoft() = default;
PairCoulSoft::PairCoulSoft(PairCoulSoft&&) noexcept = default;
PairCoulSoft& PairCoulSoft::operator=(PairCoulSoft&&) noexcept = default;

void PairCoulSoft::build(const BuildContext& ctx)
{
    derivative_ = 0;
    state_->tiles.build(ctx,
                        tile::CoulSoft{{1, 0, 1},
                                       ctx.frame.atoms.charge,
                                       static_cast<force_t>(ctx.runtime.units.coulomb_constant()),
                                       state_->inv_rc},
                        0);
}

void PairCoulSoft::invalidate_inputs(InputChange changes, const BuildContext& ctx)
{
    if (has_input_change(changes, InputChange::Charge))
        state_->tiles.gather(static_cast<cudaStream_t>(ctx.runtime.stream));
}

void PairCoulSoft::destroy(const DestroyContext& /*ctx*/) { state_->tiles.destroy(); }

std::uint64_t PairCoulSoft::graph_epoch() const { return std::bit_cast<std::uint64_t>(lambda_); }

void PairCoulSoft::on_retrieve(const BuildContext& /*ctx*/) { derivative_ = state_->tiles.derivative(); }

void PairCoulSoft::compute(const LaunchContext& ctx)
{
    state_->tiles.set_law({lambda_, alpha_sigma6_, p_});
    state_->tiles.compute(ctx, static_cast<force_t>(pair_cutoff()) * static_cast<force_t>(pair_cutoff()));
}

} // namespace ATV::cuda
