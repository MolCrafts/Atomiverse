/// @file src/cpu/potentials/pair_lj_soft.cpp
/// @brief Beutler one-leg soft-core LJ (neighbor-list walk).

#include "atomiverse/cpu/potentials/pair_lj_soft.h"

#include <array>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include "internal/soft_cross.h"

namespace ATV::cpu
{

PairLJSoft::PairLJSoft(double epsilon, double sigma, double cutoff, double alpha, double p, bool cross_only)
    : Pair(cutoff), coeffs_(epsilon, sigma, cutoff, alpha, p), cross_only_(cross_only)
{
}

void PairLJSoft::build(const BuildContext& ctx)
{
    if (!ctx.runtime.md.pair_list)
        throw std::runtime_error("PairLJSoft requires a NeighborList before the potential");
    if (cross_only_)
        internal::SoftCross::validate(ctx.frame);
    loop_.build(ctx);
    dU_dlambda_ = 0;
}

std::span<const GhostField> PairLJSoft::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtomGroupMask, "PairLJSoft")};
    return std::span(fields).first(cross_only_ ? fields.size() : fields.size() - 1);
}

void PairLJSoft::invalidate_inputs(InputChange changes, const BuildContext& ctx)
{
    if (cross_only_)
        internal::SoftCross::validate(ctx.frame);
    if (has_input_change(changes, InputChange::Identity))
        loop_.reset();
}

namespace
{

/// Beutler one-leg soft-core LJ pair, with its dU/dλ as the extra.
struct LJSoftKernel
{
    double rc_sq, sig6, eps4, vshift;
    potentials::internal::BeutlerKernel law;
    internal::SoftCross selection;

    [[nodiscard]] bool singular_at_zero(int i, int j) const { return (law.offset == 0.0 || !selection.coupled(i, j)); }
    [[nodiscard]] double cutoff_sq() const { return rc_sq; }
    [[nodiscard]] int row(int i) const { return i; }

    md::PairTermX operator()(int i, const md::PairSite& p, const md::PairChunk& /*unused*/) const
    {
        if (!selection.coupled(i, p.j))
        {
            // The hard leg has no lambda derivative, even for fractional powers.
            const potentials::internal::BeutlerKernel hard{1, 0, 1};
            const auto c = hard.lj(p.r2, sig6, eps4, vshift);
            return {c.fpair, c.energy, 0, c.fpair};
        }
        const auto c = law.lj(p.r2, sig6, eps4, vshift);
        return {c.fpair, c.energy, c.derivative, c.fpair};
    }
};

} // namespace

void PairLJSoft::compute(const LaunchContext& ctx)
{
    const LJSoftKernel kernel{pair_cutoff() * pair_cutoff(),
                              coeffs_.sigma6,
                              coeffs_.eps4,
                              coeffs_.shift,
                              {lambda_, coeffs_.alpha_sigma6, coeffs_.power},
                              {ctx.frame, cross_only_}};
    const md::PairTotals sums = loop_.run(ctx, kernel, "PairLJSoft");
    sums.flush_to(ctx);
    dU_dlambda_ = sums.extra;
}

} // namespace ATV::cpu
