#include "atomiverse/cpu/potentials/pair_coul_slater_cut.h"
#include "atomiverse/potentials/internal/damped_coulomb.h"

#include <cmath>
#include <stdexcept>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu
{
namespace
{
struct SlaterKernel
{
    const StorageReal* charges;
    const double* scales;
    double rc_sq, constant, decay;

    [[nodiscard]] double cutoff_sq() const { return rc_sq; }
    [[nodiscard]] double row(int i) const { return constant * charges[i]; }
    [[nodiscard]] bool skip(double kqi) const { return kqi == 0; }
    [[nodiscard]] bool singular_at_zero(int /*i*/, int /*j*/) const { return false; }

    // One exponential supplies U and -U'/r per unit charge product, for
    // both SIMD batches and the scalar walk of uncached special pairs.
    template <class T>
    [[nodiscard]] potentials::PairContribution<T> factors(T r2) const
    {
        const T r = xsimd::sqrt(r2);
        // Beyond 750 the exponential underflows. Bound the polynomial too.
        const T t = xsimd::min(T(2) * (r / T(decay)), T(750));
        const T h = xsimd::exp(-t);
        const auto small = t < T(0.125);
        const T inv = T(1) / xsimd::select(small, T(1), r);
        T energy = (T(1) - (T(1) + T(0.5) * t) * h) * inv;
        T force = (T(1) - (T(1) + t + T(0.5) * t * t) * h) * inv * inv * inv;
        if (xsimd::any(small))
        {
            // Factor h out of both differences. S = sum_{n=3..12} t^(n-3)/n!
            // omits less than 1e-18 relative at t <= 1/8 and includes t=0.
            T s(1.0 / 479001600);
            for (double c : {1.0 / 39916800, 1.0 / 3628800, 1.0 / 362880, 1.0 / 40320, 1.0 / 5040, 1.0 / 720, 1.0 / 120,
                             1.0 / 24, 1.0 / 6})
                s = T(c) + t * s;
            const T a = h / T(decay);
            energy = xsimd::select(small, a * (T(1) + t + T(2) * t * t * s), energy);
            force = xsimd::select(small, T(8) * a * s / T(decay) / T(decay), force);
        }
        return {force, energy};
    }

    void prepare(double /*kqi*/, const double* r2, int n, md::PairChunk& chunk) const
    {
        using Batch = xsimd::batch<double>;
        for (int k = 0; k < n; k += Batch::size)
        {
            const auto result = factors(Batch::load_aligned(r2 + k));
            result.energy.store_aligned(chunk.a + k);
            result.fpair.store_aligned(chunk.b + k);
        }
    }

    md::PairTerm operator()(double kqi, const md::PairSite& p, const md::PairChunk& chunk) const
    {
        const double q = kqi * charges[p.j] * (scales ? scales[p.entry] : 1);
        return {q * chunk.b[p.k], q * chunk.a[p.k]};
    }

    [[nodiscard]] md::PairTerm term(double kqi, int j, double scale, double r2) const
    {
        const auto result = factors(r2);
        const double q = kqi * charges[j] * scale;
        return {q * result.fpair, q * result.energy};
    }
};
} // namespace

PairCoulSlaterCut::PairCoulSlaterCut(double decay_length, double cutoff)
    : PairPotential(cutoff), decay_length_(decay_length)
{
    if (!std::isfinite(decay_length) || decay_length <= 0 || !std::isfinite(cutoff) || cutoff <= 0)
        throw std::invalid_argument("Slater decay length and cutoff must be finite and positive");
}

void PairCoulSlaterCut::set_special_bonds(double s12, double s13, double s14)
{
    potentials::internal::DampedCoulomb<false>::validate_weights(s12, s13, s14);
    if (resolved_constant_)
        throw std::logic_error("Configure Slater electrostatics before starting the run");
    weights_ = {s12, s13, s14};
}

void PairCoulSlaterCut::set_coulomb_constant(double k)
{
    if (!std::isfinite(k) || k <= 0)
        throw std::invalid_argument("Coulomb constant must be finite and positive");
    if (resolved_constant_)
        throw std::logic_error("Configure Slater electrostatics before starting the run");
    coulomb_ = k;
}

void PairCoulSlaterCut::build(const BuildContext& ctx)
{
    const auto& frame = ctx.frame;
    if (!frame.has("atoms", kAtom_charge.key))
        throw std::invalid_argument("Supply atoms.charge for Slater electrostatics");
    if (frame.has_bonded() && weights_ != std::array<double, 3>{1, 1, 1})
    {
        const auto bonds = frame.span(kAtom_num_bond);
        const auto counts = frame.span(kAtom_nspecial);
        for (int i = 0; i < owned_count(ctx); ++i)
        {
            if (bonds[i] && !counts(i, 0))
                throw std::invalid_argument("Call Frame::build_special_list() after adding bonds");
        }
    }
    special_.build(frame, weights_[0], weights_[1], weights_[2]);
    loop_.build(ctx);
    resolved_constant_ = coulomb_.value_or(ctx.runtime.units.coulomb_constant());
}

void PairCoulSlaterCut::compute(const LaunchContext& ctx)
{
    if (!resolved_constant_)
        throw std::logic_error("Slater electrostatics requires a built evaluator");
    const auto& frame = ctx.frame;
    const double rc_sq = cutoff() * cutoff();
    const auto& pairs = md::PairLoop::covering_list(ctx, rc_sq, "coul/slater/cut");
    const auto [rows, scales, direct] = special_.rows(frame, pairs);
    const SlaterKernel kernel{frame.span(kAtom_charge).data(), scales, rc_sq, *resolved_constant_, decay_length_};
    const auto sums = direct ? loop_.run(ctx, rows, internal::SpecialPairRows::Direct{kernel, special_.topology(frame)})
                             : loop_.run(ctx, rows, kernel);
    sums.flush_to(ctx);
}

void PairCoulSlaterCut::destroy(const DestroyContext& /*ctx*/)
{
    resolved_constant_.reset();
    special_ = {};
    loop_.reset();
}
} // namespace ATV::cpu
