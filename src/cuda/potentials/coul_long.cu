/// @file cuda/potentials/coul_long.cu
#include "atomiverse/cuda/potentials/coul_long.cuh"
#include "internal/coulomb_pair.cuh"
#include <variant>

namespace ATV::cuda {
struct CoulLong::State {
    internal::CoulombWeights weights;
    using Ordinary = internal::ClusterTileEngine<tile::Coulomb>;
    using Weighted = internal::ClusterTileEngine<internal::CoulombPair<true>>;
    std::variant<Ordinary, Weighted> tiles;
};

CoulLong::CoulLong(double alpha, double cutoff)
    : Pair(cutoff), alpha_(alpha), state_(std::make_unique<State>()) {
    if (!(alpha > 0 && std::isfinite(alpha)))
        throw std::invalid_argument("CoulLong: alpha must be > 0");
    if (!(cutoff > 0 && std::isfinite(cutoff)))
        throw std::invalid_argument("CoulLong: cutoff must be > 0");
}

CoulLong::~CoulLong() = default;
CoulLong::CoulLong(CoulLong&&) noexcept = default;
CoulLong& CoulLong::operator=(CoulLong&&) noexcept = default;

CoulLong& CoulLong::set_special_bonds(double s12, double s13, double s14) & {
    state_->weights.set(s12, s13, s14);
    return *this;
}
CoulLong CoulLong::set_special_bonds(double s12, double s13, double s14) && {
    set_special_bonds(s12, s13, s14);
    return std::move(*this);
}

void CoulLong::build(const BuildContext& ctx) {
    const potentials::CoulKernel kernel{ctx.runtime.units.coulomb_constant(),
                                        alpha_, cutoff_ * cutoff_};
    // Only weighted pairs need to gather and shuffle row identities.
    if (state_->weights.ordinary())
        state_->tiles.emplace<State::Ordinary>().build(
            ctx, tile::Coulomb{kernel, ctx.frame.atoms.charge}, 0);
    else
        state_->tiles.emplace<State::Weighted>().build(
            ctx, {ctx.frame, kernel, state_->weights}, 0);
}

void CoulLong::invalidate_inputs(InputChange changes, const BuildContext& ctx) {
    if (has_input_change(changes, InputChange::Charge))
        std::visit(
            [&](auto& tiles) {
                tiles.gather(static_cast<cudaStream_t>(ctx.runtime.stream));
            },
            state_->tiles);
}

void CoulLong::destroy(const DestroyContext&) {
    std::visit([](auto& tiles) { tiles.destroy(); }, state_->tiles);
}

void CoulLong::compute(const LaunchContext& ctx) {
    std::visit(
        [&](const auto& tiles) {
            tiles.compute(ctx, force_t(cutoff_) * force_t(cutoff_));
        },
        state_->tiles);
}
void CoulLong::add_curvature(const LaunchContext& ctx,
                             const CurvatureRows& rows) {
    std::visit(
        [&](const auto& tiles) {
            tiles.curvature(ctx, force_t(cutoff_) * force_t(cutoff_), rows);
        },
        state_->tiles);
}

} // namespace ATV::cuda
