/// @file src/cpu/potentials/pair_coul_soft.cpp
/// @brief Beutler one-leg soft-core Coulomb (neighbor-list walk).

#include "atomiverse/cpu/potentials/pair_coul_soft.h"

#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include "internal/soft_cross.h"

namespace ATV::cpu
{

PairCoulSoft::PairCoulSoft(double cutoff, double sigma_c, double alpha, double p, bool cross_only)
    : Pair(cutoff), coeffs_(cutoff, sigma_c, alpha, p), cross_only_(cross_only)
{
}

void PairCoulSoft::build(const BuildContext& ctx)
{
    if (!ctx.runtime.md.pair_list)
        throw std::runtime_error("PairCoulSoft requires a NeighborList before the potential");
    if (cross_only_)
        internal::SoftCross::validate(ctx.frame);
    loop_.build(ctx);
    dU_dlambda_ = 0;
}

std::span<const GhostField> PairCoulSoft::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_charge, "PairCoulSoft"),
                                          GhostField::read_stable(kAtomGroupMask, "PairCoulSoft")};
    return std::span(fields).first(cross_only_ ? fields.size() : fields.size() - 1);
}

void PairCoulSoft::invalidate_inputs(InputChange changes, const BuildContext& ctx)
{
    if (cross_only_)
        internal::SoftCross::validate(ctx.frame);
    if (has_input_change(changes, InputChange::Identity))
        loop_.reset();
}

namespace
{

/// Beutler one-leg soft-core Coulomb pair, with its dU/dλ as the extra.
struct CoulSoftKernel
{
    const StorageReal* q = nullptr;
    double rc_sq, inv_rc, qqr2e;
    potentials::internal::BeutlerKernel law;
    internal::SoftCross selection;

    struct Row
    {
        int i;
        double qi;
    };

    [[nodiscard]] bool singular_at_zero(int i, int j) const
    {
        return (law.offset == 0.0 || !selection.coupled(i, j)) && q[j] != 0.0;
    }
    [[nodiscard]] double cutoff_sq() const { return rc_sq; }
    [[nodiscard]] Row row(int i) const { return {i, static_cast<double>(q[i])}; }
    [[nodiscard]] bool skip(const Row& ri) const { return ri.qi == 0.0; }

    md::PairTermX operator()(const Row& ri, const md::PairSite& p, const md::PairChunk& /*unused*/) const
    {
        const double qj = q[p.j];
        if (qj == 0.0)
            return {};
        const double qq = qqr2e * ri.qi * qj;
        if (!selection.coupled(ri.i, p.j))
        {
            const double g = qq / std::sqrt(p.r2);
            const double fpair = g / p.r2;
            return {fpair, g - qq * inv_rc, 0, fpair};
        }
        const auto c = law.coulomb(p.r2, qq, inv_rc);
        return {c.fpair, c.energy, c.derivative, c.fpair};
    }
};

} // namespace

void PairCoulSoft::compute(const LaunchContext& ctx)
{
    const CoulSoftKernel kernel{std::as_const(ctx.frame).span(kAtom_charge).data(),
                                pair_cutoff() * pair_cutoff(),
                                coeffs_.inv_rc,
                                ctx.runtime.units.coulomb_constant(),
                                {lambda_, coeffs_.alpha_sigma6, coeffs_.power},
                                {ctx.frame, cross_only_}};
    const md::PairTotals sums = loop_.run(ctx, kernel, "PairCoulSoft");
    sums.flush_to(ctx);
    dU_dlambda_ = sums.extra;
}

} // namespace ATV::cpu
