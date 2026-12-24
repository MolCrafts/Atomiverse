/// @file src/cpu/potentials/pair_coul_soft.cpp
/// @brief Beutler/GROMACS one-leg soft-core Coulomb (neighbor-list walk).

#include "atomiverse/cpu/potentials/pair_coul_soft.h"
#include "atomiverse/core/pair_kernel.h"

#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV {
namespace cpu {

PairCoulSoft::PairCoulSoft(double cutoff, double sigma_c, double alpha,
                           double p)
    : Pair(cutoff), sigma_c_(sigma_c), alpha_(alpha), p_(p) {
    if (!(cutoff > 0.0))
        throw std::invalid_argument("PairCoulSoft: cutoff must be > 0");
    if (!(sigma_c > 0.0))
        throw std::invalid_argument("PairCoulSoft: sigma_c must be > 0");
    if (!(alpha > 0.0))
        throw std::invalid_argument("PairCoulSoft: alpha must be > 0");
    if (!(p > 0.0))
        throw std::invalid_argument("PairCoulSoft: p must be > 0");

    sigma6_ = sigma_c * sigma_c * sigma_c * sigma_c * sigma_c * sigma_c;
    cutoff_sq_ = cutoff * cutoff;
    inv_rc_ = 1.0 / cutoff;
}

void PairCoulSoft::build(const BuildContext& ctx) {
    loop_.reset();
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(n_threads, ctx.frame.capacity());
    dU_dlambda_ = 0;
}

void PairCoulSoft::destroy(const DestroyContext&) {}

namespace {

/// Beutler one-leg soft-core Coulomb pair, with its dU/dλ as the extra.
struct CoulSoftKernel {
    const StorageReal* q = nullptr;
    double rc_sq, inv_rc, qqr2e;
    potentials::internal::BeutlerKernel law;

    struct Row {
        double qi;
    };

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
    auto& f = ctx.frame;
    if (!ctx.runtime.md.pair_list) {
        throw std::runtime_error(
            "PairCoulSoft::compute: runtime.md.pair_list is null");
    }
    const auto& pairs = *ctx.runtime.md.pair_list;

    const CoulSoftKernel kernel{f.span(kAtom_charge).data(),
                                cutoff_sq_,
                                inv_rc_,
                                ctx.runtime.units.coulomb_constant(),
                                {lambda, alpha_ * sigma6_, p_}};
    const md::PairTotals sums = loop_.run(ctx, md::PairRows::of(pairs), kernel);
    f.meta.get(kEnergy) += sums.energy;
    f.meta.get(kEnergyPair) += sums.energy;
    if (ctx.stress_requested)
        sums.virial.flush_to(f.meta.get(kStress));
    dU_dlambda_ = sums.extra;
}

} // namespace cpu
} // namespace ATV
