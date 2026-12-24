/// @file cuda/potentials/pair_coul_soft.cu
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/potentials/pair_coul_soft.cuh"
#include "internal/cluster_tile.cuh"
#include <bit>
#include <cmath>
#include <stdexcept>

namespace ATV::cuda {

struct PairCoulSoft::State {
    internal::ClusterTileEngine<tile::CoulSoft> tiles;
};

PairCoulSoft::PairCoulSoft(double cutoff, double sigma_c, double alpha,
                           double p)
    : Pair(cutoff), p_(p), state_(std::make_unique<State>()) {
    if (!(cutoff > 0.0))
        throw std::invalid_argument("PairCoulSoft: cutoff must be > 0");
    if (!(sigma_c > 0.0))
        throw std::invalid_argument("PairCoulSoft: sigma_c must be > 0");
    if (!(alpha > 0.0))
        throw std::invalid_argument("PairCoulSoft: alpha must be > 0");
    if (!(p > 0.0))
        throw std::invalid_argument("PairCoulSoft: p must be > 0");

    const double sigma6 =
        sigma_c * sigma_c * sigma_c * sigma_c * sigma_c * sigma_c;
    alpha_sigma6_ = alpha * sigma6;
}

PairCoulSoft::~PairCoulSoft() = default;
PairCoulSoft::PairCoulSoft(PairCoulSoft&&) noexcept = default;
PairCoulSoft& PairCoulSoft::operator=(PairCoulSoft&&) noexcept = default;

void PairCoulSoft::build(const BuildContext& ctx) {
    derivative_ = 0;
    state_->tiles.build(
        ctx,
        tile::CoulSoft{{1, 0, 1},
                       ctx.frame.atoms.charge,
                       force_t(ctx.runtime.units.coulomb_constant()),
                       force_t(1 / cutoff_)},
        0);
}

void PairCoulSoft::invalidate_inputs(InputChange changes,
                                     const BuildContext& ctx) {
    if (has_input_change(changes, InputChange::Charge))
        state_->tiles.gather(static_cast<cudaStream_t>(ctx.runtime.stream));
}

void PairCoulSoft::destroy(const DestroyContext&) { state_->tiles.destroy(); }

std::uint64_t PairCoulSoft::graph_epoch() const {
    return std::bit_cast<std::uint64_t>(lambda);
}

void PairCoulSoft::on_retrieve(const BuildContext&) {
    derivative_ = state_->tiles.derivative();
}

void PairCoulSoft::compute(const LaunchContext& ctx) {
    state_->tiles.set_law({lambda, alpha_sigma6_, p_});
    state_->tiles.compute(ctx, force_t(cutoff_) * force_t(cutoff_));
}

} // namespace ATV::cuda
