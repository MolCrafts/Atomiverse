#include "atomiverse/cpu/potentials/pair_lj_smooth.h"

#include <cmath>
#include <stdexcept>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu
{

PairLJSmooth::PairLJSmooth(double epsilon, double sigma, double inner, double cutoff, bool energy_shift)
    : PairPotential(cutoff), lj_{epsilon, sigma * sigma, cutoff * cutoff, 0}, sigma_(sigma), inner_(inner),
      energy_shift_(energy_shift), inner_sq_(inner * inner)
{
    if (!(epsilon >= 0 && sigma > 0 && inner > 0 && inner <= cutoff && inner_sq_ > 0 && lj_.sigma_sq > 0) ||
        !std::isfinite(24 * epsilon) || !std::isfinite(lj_.sigma_sq) || !std::isfinite(lj_.cutoff_sq))
    {
        throw std::invalid_argument("PairLJSmooth requires finite epsilon >= 0, sigma > 0 and 0 < inner <= cutoff "
                                    "with representable squared lengths");
    }
    if (epsilon == 0)
        return;

    const auto core = lj_.raw(inner_sq_, 0., 0.);
    double edge = core.energy;
    if (inner < cutoff)
    {
        // F. Leoni et al., Phys. Rev. Lett. 134, 128201 (2025), supplemental material.
        // Match F and F' at inner and set both to zero at cutoff. With y = (cutoff-r)/h
        // the unique cubic is y² (quadratic + cubic y). Integrate from r to cutoff
        // so the shifted energy retains its triple root even next to the cutoff.
        const double h = cutoff - inner;
        inv_width_ = 1 / h;
        const double q2 = lj_.sigma_sq / inner_sq_;
        const double q = q2 * q2 * q2;
        const double force = inner * core.fpair;
        const double slope = 24 * epsilon * q * (7 - 26 * q) / inner_sq_;
        quadratic_ = 3 * force + h * slope;
        cubic_ = -2 * force - h * slope;
        edge -= h * (force / 2 + h * slope / 12);
    }
    if (!std::isfinite(edge) || !std::isfinite(core.fpair) || !std::isfinite(quadratic_) || !std::isfinite(cubic_) ||
        !std::isfinite(inv_width_))
        throw std::invalid_argument("PairLJSmooth coefficients exceed the representable range");
    lj_.v_shift = energy_shift ? edge : 0;
    shell_offset_ = energy_shift ? 0 : edge;
}

template <bool Smooth>
struct PairLJSmooth::Kernel
{
    const PairLJSmooth& pair;

    [[nodiscard]] bool singular_at_zero(int /*unused*/) const { return pair.epsilon() != 0; }
    [[nodiscard]] double cutoff_sq() const { return pair.lj_.cutoff_sq; }
    [[nodiscard]] int row(int /*unused*/) const { return 0; }
    [[nodiscard]] bool skip(int /*unused*/) const { return pair.epsilon() == 0; }

    // Evaluate both laws in batches on the compacted half list. Clamp the
    // unused shell lanes to the join so a narrow shell never extrapolates
    // deep into the core. PairLoop scatters and sums in neighbor order.
    void prepare(int /*unused*/, const double* r2, int count, md::PairChunk& chunk) const
        requires Smooth
    {
        using B = xsimd::batch<double>;
        const B inner_sq(pair.inner_sq_);
        const B quadratic(pair.quadratic_);
        for (int k = 0; k < count; k += B::size)
        {
            const B rr = B::load_aligned(r2 + k);
            const auto shell = rr >= inner_sq;
            const auto core = pair.lj_.raw(rr, B(0.), B(0.));
            const B r = xsimd::sqrt(xsimd::max(rr, inner_sq));
            const B dr = B(pair.pair_cutoff()) - r;
            const B y = dr * B(pair.inv_width_);
            const B linear = B(pair.cubic_) * y;
            const B force = y * y * (quadratic + linear) / r;
            const B energy = B(pair.shell_offset_) + dr * y * y * (quadratic / B(3.) + linear / B(4.));
            xsimd::select(shell, force, core.fpair).store_aligned(chunk.a + k);
            xsimd::select(shell, energy, core.energy).store_aligned(chunk.b + k);
        }
    }

    md::PairTerm operator()(int /*unused*/, const md::PairSite& p, const md::PairChunk& chunk) const
    {
        if constexpr (Smooth)
            return {chunk.a[p.k], chunk.b[p.k]};
        const auto core = pair.lj_.raw(p.r2, 0., 0.);
        return {core.fpair, core.energy};
    }
};

void PairLJSmooth::compute(const LaunchContext& ctx)
{
    const auto sums = inner_ == pair_cutoff() ? loop_.run(ctx, Kernel<false>{*this}, "PairLJSmooth")
                                              : loop_.run(ctx, Kernel<true>{*this}, "PairLJSmooth");
    sums.flush_to(ctx);
}

} // namespace ATV::cpu
