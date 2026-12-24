/// @file src/cpu/potentials/pair_lj_soft.cpp
/// @brief Beutler/GROMACS one-leg soft-core LJ (neighbor-list walk).

#include "atomiverse/cpu/potentials/pair_lj_soft.h"
#include "atomiverse/core/pair_kernel.h"

#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV {
namespace cpu {

PairLJSoft::PairLJSoft(double epsilon, double sigma, double cutoff,
                       double alpha, double p)
    : Pair(cutoff), epsilon_(epsilon), sigma_(sigma), alpha_(alpha), p_(p) {
    if (!(epsilon > 0.0))
        throw std::invalid_argument("PairLJSoft: epsilon must be > 0");
    if (!(sigma > 0.0))
        throw std::invalid_argument("PairLJSoft: sigma must be > 0");
    if (!(cutoff > 0.0))
        throw std::invalid_argument("PairLJSoft: cutoff must be > 0");
    if (!(alpha > 0.0))
        throw std::invalid_argument("PairLJSoft: alpha must be > 0");
    if (!(p > 0.0))
        throw std::invalid_argument("PairLJSoft: p must be > 0");

    sigma6_ = sigma * sigma * sigma * sigma * sigma * sigma;
    cutoff_sq_ = cutoff * cutoff;
    const double r2inv = 1.0 / cutoff_sq_;
    const double r6inv = r2inv * r2inv * r2inv * sigma6_;
    v_shift_ = 4.0 * epsilon_ * (r6inv * r6inv - r6inv);
}

void PairLJSoft::build(const BuildContext& ctx) {
    loop_.reset();
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(n_threads, ctx.frame.capacity());
    dU_dlambda_ = 0;
}

void PairLJSoft::destroy(const DestroyContext&) {}

namespace {

/// Beutler one-leg soft-core LJ pair, with its dU/dλ as the extra.
struct LJSoftKernel {
    double rc_sq, sig6, eps4, vshift;
    potentials::internal::BeutlerKernel law;

    double cutoff_sq() const { return rc_sq; }
    int row(int) const { return 0; }

    md::PairTermX operator()(int, const md::PairSite& p,
                             const md::PairChunk&) const {
        const auto c = law.lj(p.r2, sig6, eps4, vshift);
        return {c.fpair, c.energy, c.derivative, c.fpair};
    }
};

} // namespace

void PairLJSoft::compute(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    if (!ctx.runtime.md.pair_list) {
        throw std::runtime_error(
            "PairLJSoft::compute: runtime.md.pair_list is null. Did you add a "
            "NeighborList ahead of the soft LJ potential?");
    }
    const auto& pairs = *ctx.runtime.md.pair_list;

    const LJSoftKernel kernel{cutoff_sq_,
                              sigma6_,
                              4.0 * epsilon_,
                              v_shift_,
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
