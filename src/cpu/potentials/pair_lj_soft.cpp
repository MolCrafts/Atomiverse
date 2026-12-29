/// @file src/cpu/potentials/pair_lj_soft.cpp
/// @brief Beutler one-leg soft-core LJ (neighbor-list walk).

#include "atomiverse/cpu/potentials/pair_lj_soft.h"

#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

namespace ATV::cpu
{

PairLJSoft::PairLJSoft(double epsilon, double sigma, double cutoff, double alpha, double p)
    : Pair(cutoff), coeffs_(epsilon, sigma, cutoff, alpha, p)
{
}

void PairLJSoft::build(const BuildContext& ctx)
{
    loop_.build(ctx);
    dU_dlambda_ = 0;
}

namespace
{

/// Beutler one-leg soft-core LJ pair, with its dU/dλ as the extra.
struct LJSoftKernel
{
    double rc_sq, sig6, eps4, vshift;
    potentials::internal::BeutlerKernel law;

    [[nodiscard]] bool singular_at_zero(int /*unused*/) const { return law.offset == 0.0; }
    [[nodiscard]] double cutoff_sq() const { return rc_sq; }
    [[nodiscard]] int row(int /*unused*/) const { return 0; }

    md::PairTermX operator()(int /*unused*/, const md::PairSite& p, const md::PairChunk& /*unused*/) const
    {
        const auto c = law.lj(p.r2, sig6, eps4, vshift);
        return {c.fpair, c.energy, c.derivative, c.fpair};
    }
};

} // namespace

void PairLJSoft::compute(const LaunchContext& ctx)
{
    if (!ctx.runtime.md.pair_list)
    {
        throw std::runtime_error("PairLJSoft::compute: runtime.md.pair_list is null. Did you add a "
                                 "NeighborList ahead of the soft LJ potential?");
    }
    const auto& pairs = *ctx.runtime.md.pair_list;

    const LJSoftKernel kernel{pair_cutoff() * pair_cutoff(),
                              coeffs_.sigma6,
                              coeffs_.eps4,
                              coeffs_.shift,
                              {lambda_, coeffs_.alpha_sigma6, coeffs_.power}};
    const md::PairTotals sums = loop_.run(ctx, md::PairRows::of(pairs), kernel);
    sums.flush_to(ctx);
    dU_dlambda_ = sums.extra;
}

} // namespace ATV::cpu
