#include "atomiverse/cpu/potentials/bond_fene_nm.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "internal/resolve_bonds.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string_view>

namespace ATV::cpu
{
BondFeneNM::BondFeneNM(const std::vector<double>& K, const std::vector<double>& R0, const std::vector<double>& E0,
                       const std::vector<double>& r0, const std::vector<double>& n, const std::vector<double>& m)
{
    if (K.empty() || R0.size() != K.size() || E0.size() != K.size() || r0.size() != K.size() || n.size() != K.size() ||
        m.size() != K.size())
        throw std::invalid_argument("BondFeneNM: supply equal nonempty K, R0, E0, r0, n and m tables");
    coeffs_.reserve(K.size());
    for (std::size_t i = 0; i < K.size(); ++i)
    {
        const double extension2 = R0[i] * R0[i];
        const double cutoff2 = r0[i] * r0[i];
        const double spring = -0.5 * K[i] * extension2;
        if (!(K[i] > 0 && R0[i] > 0 && r0[i] > 0 && E0[i] >= 0 && n[i] > 0 && m[i] > 0 && n[i] != m[i]) ||
            !std::isfinite(E0[i]) || !std::isfinite(n[i]) || !std::isfinite(m[i]) || !std::isfinite(spring) ||
            spring == 0 || !std::isfinite(cutoff2) || cutoff2 == 0)
            throw std::invalid_argument("BondFeneNM: require finite positive K, R0, r0, distinct positive exponents, "
                                        "nonnegative E0 and representable squared scales");
        coeffs_.push_back({K[i], R0[i], E0[i], r0[i], n[i], m[i], extension2, cutoff2, spring, std::abs(n[i] - m[i])});
    }
}

void BondFeneNM::build(const BuildContext& ctx)
{
    cache_.flat.reserve(std::size_t{3} * ctx.frame.capacity() * ctx.frame.meta.get(kBondPerAtom));
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void BondFeneNM::compute(const LaunchContext& ctx)
{
    const bool rebuild = cache_.stale(ctx);
    const auto invalid = rebuild ? internal::resolve_bonds(ctx, cache_, coeffs_.size(),
                                                           "supply coefficients for every zero-based bond type")
                                 : std::string_view{};
    cache_.require_complete(ctx, "BondFeneNM", invalid);
    if (rebuild)
        cache_.mark_built(ctx);
    if (cache_.flat.empty())
        return;

    auto& f = ctx.frame;
    const auto x = f.span(kAtom_x);
    const auto y = f.span(kAtom_y);
    const auto z = f.span(kAtom_z);
    const int* tuples = cache_.flat.data();
    md::ForcePass pass(ctx);
    enum Fault
    {
        clamped = 1,
        stretched = 2,
        singular = 4
    };
    pass.for_each_chunk(static_cast<int>(cache_.flat.size() / 3),
                        [&](int chunk, int begin, int end, md::ForceRows rows) {
                            double energy = 0;
                            md::Voigt6 virial;
                            int faults = 0;
                            for (std::ptrdiff_t t = begin; t < end; ++t)
                            {
                                const int i = tuples[3 * t];
                                const int j = tuples[3 * t + 1];
                                const auto& a = coeffs_[tuples[3 * t + 2]];
                                double dx = static_cast<double>(x[i]) - x[j];
                                double dy = static_cast<double>(y[i]) - y[j];
                                double dz = static_cast<double>(z[i]) - z[j];
                                f.box.min_image(dx, dy, dz);
                                const double s = dx * dx + dy * dy + dz * dz;
                                if (!std::isfinite(s) || s == 0)
                                {
                                    faults |= singular;
                                    continue;
                                }
                                double q = 1 - s / a.extension2;
                                if (q < 0.02)
                                {
                                    if (q <= -0.21)
                                    {
                                        faults |= stretched;
                                        continue;
                                    }
                                    faults |= clamped;
                                    q = 0.02;
                                }
                                energy += a.spring * std::log(q);
                                double g = -a.K / q;
                                if (s < a.cutoff2 && a.E0 > 0)
                                {
                                    // For x = r0/r, h = max(n,m), D = |n-m|, factor x^h from both
                                    // powers. expm1 keeps (1-x^-D)/D accurate for adjacent exponents.
                                    // U = E0 x^h (h (1-x^-D)/D - 1), g = -(dU/dr)/r.
                                    const double h = std::max(a.n, a.m);
                                    const double log_x = std::log(a.r0 / std::sqrt(s));
                                    const double base = a.E0 * std::exp(h * log_x);
                                    const double diff = -std::expm1(-a.gap * log_x) / a.gap;
                                    energy += base * (h * diff - 1);
                                    g += base * a.n * a.m * diff / s;
                                }
                                const double fx = g * dx;
                                const double fy = g * dy;
                                const double fz = g * dz;
                                if (ctx.forces_requested)
                                {
                                    rows.fx[i] += fx;
                                    rows.fy[i] += fy;
                                    rows.fz[i] += fz;
                                    rows.fx[j] -= fx;
                                    rows.fy[j] -= fy;
                                    rows.fz[j] -= fz;
                                }
                                if (ctx.stress_requested)
                                    virial.add_pair(dx, dy, dz, fx, fy, fz);
                            }
                            pass.store(chunk, energy, virial, faults);
                        });
    int faults = 0;
    for (int c = 0; c < pass.chunks(); ++c)
        faults |= static_cast<int>(pass.sums(c)[md::ForcePass::kExtra]);
    if (faults & singular)
        throw std::runtime_error("BondFeneNM: require a finite, positive bond length");
    if (faults & stretched)
        throw std::runtime_error("BondFeneNM: overstretched bond (q <= -0.21)");
    if (faults & clamped)
        ATV_WARN("BondFeneNM: stretched bond, clamping q to 0.02");
    const double energy = pass.energy();
    f.meta.get(kEnergy) += energy;
    f.meta.get(kEnergyBond) += energy;
    if (ctx.stress_requested)
        pass.virial().flush_to(f.meta.get(kStress));
}

void BondFeneNM::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
