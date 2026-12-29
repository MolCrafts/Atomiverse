/// @file cuda/potentials/pair_coul_cut.cu
#include "atomiverse/cuda/potentials/pair_coul_cut.cuh"
#include "internal/coulomb_pair.cuh"

namespace ATV::cuda
{
struct PairCoulCut::State
{
    internal::CoulombWeights weights;
    internal::ClusterTileEngine<internal::CoulombPair<false>> tiles;
};

bool PairCoulCut::excludes_14() const { return state_->weights.shell[2] == 0; }

PairCoulCut::PairCoulCut(double cutoff) : Pair(cutoff), state_(std::make_unique<State>())
{
    if (!(cutoff > 0 && std::isfinite(cutoff)))
        throw std::invalid_argument("PairCoulCut: expected a finite positive cutoff");
}
void PairCoulCut::set_coulomb_constant(double k)
{
    if (!(k > 0 && std::isfinite(k)))
        throw std::invalid_argument("PairCoulCut: expected a finite positive Coulomb constant");
    constant_ = k;
}

PairCoulCut::~PairCoulCut() = default;
PairCoulCut::PairCoulCut(PairCoulCut&&) noexcept = default;
PairCoulCut& PairCoulCut::operator=(PairCoulCut&&) noexcept = default;

void PairCoulCut::set_special_bonds(double s12, double s13, double s14) { state_->weights.set(s12, s13, s14); }

void PairCoulCut::build(const BuildContext& ctx)
{
    const potentials::CoulKernel kernel{constant_.value_or(ctx.runtime.units.coulomb_constant()), 0,
                                        pair_cutoff() * pair_cutoff()};
    state_->tiles.build(ctx, {ctx.frame, kernel, state_->weights}, 0);
}

void PairCoulCut::invalidate_inputs(InputChange changes, const BuildContext& ctx)
{
    if (has_input_change(changes, InputChange::Charge))
        state_->tiles.gather(static_cast<cudaStream_t>(ctx.runtime.stream));
}

void PairCoulCut::destroy(const DestroyContext& /*ctx*/) { state_->tiles.destroy(); }

void PairCoulCut::compute(const LaunchContext& ctx)
{
    state_->tiles.compute(ctx, static_cast<force_t>(pair_cutoff()) * static_cast<force_t>(pair_cutoff()));
}
} // namespace ATV::cuda
