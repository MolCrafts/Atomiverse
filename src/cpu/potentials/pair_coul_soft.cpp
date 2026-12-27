/// @file src/cpu/potentials/pair_coul_soft.cpp
/// @brief Beutler/GROMACS one-leg soft-core Coulomb (neighbor-list walk).

#include "atomiverse/cpu/potentials/pair_coul_soft.h"

#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

namespace ATV {
namespace cpu {

PairCoulSoft::PairCoulSoft(double cutoff, double sigma_c, double alpha,
                           double p)
    : Pair(cutoff), coeffs_(cutoff, sigma_c, alpha, p) {}

void PairCoulSoft::build(const BuildContext& ctx) {
    loop_.build(ctx);
    dU_dlambda_ = 0;
}

namespace {

/// Beutler one-leg soft-core Coulomb pair, with its dU/dλ as the extra.
struct CoulSoftKernel {
    const StorageReal* q = nullptr;
    double rc_sq, inv_rc, qqr2e;
    potentials::internal::BeutlerKernel law;

    struct Row {
        double qi;
    };

    bool singular_at_zero(int j) const {
        return law.offset == 0.0 && q[j] != 0.0;
    }
    double cutoff_sq() const { return rc_sq; }
    Row row(int i) const { return {static_cast<double>(q[i])}; }
    bool skip(const Row& ri) const { return ri.qi == 0.0; }

    md::PairTermX operator()(const Row& ri, const md::PairSite& p,
                             const md::PairChunk&) const {
        const double qj = q[p.j];
        if (qj == 0.0)
            return {};
        const auto c = law.coulomb(p.r2, qqr2e * ri.qi * qj, inv_rc);
        return {c.fpair, c.energy, c.derivative, c.fpair};
    }
};

} // namespace

void PairCoulSoft::compute(const LaunchContext& ctx) {
    if (!ctx.runtime.md.pair_list) {
        throw std::runtime_error(
            "PairCoulSoft::compute: runtime.md.pair_list is null");
    }
    const auto& pairs = *ctx.runtime.md.pair_list;

    const CoulSoftKernel kernel{ctx.frame.span(kAtom_charge).data(),
                                cutoff_ * cutoff_,
                                coeffs_.inv_rc,
                                ctx.runtime.units.coulomb_constant(),
                                {lambda, coeffs_.alpha_sigma6, coeffs_.power}};
    const md::PairTotals sums = loop_.run(ctx, md::PairRows::of(pairs), kernel);
    sums.flush_to(ctx);
    dU_dlambda_ = sums.extra;
}

} // namespace cpu
} // namespace ATV
