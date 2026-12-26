#include "atomiverse/cpu/potentials/bond_morse.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/resolve_view.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu {

BondMorse::BondMorse(std::vector<double> D0, std::vector<double> alpha,
                     std::vector<double> r0) {
    if (D0.empty() || D0.size() != alpha.size() || D0.size() != r0.size())
        throw std::invalid_argument(
            "BondMorse: supply matching nonempty D0, alpha and r0 tables");
    coeffs_.reserve(D0.size());
    for (std::size_t t = 0; t < D0.size(); ++t) {
        for (double value : {D0[t], alpha[t], r0[t]})
            if (!std::isfinite(value) || value <= 0)
                throw std::invalid_argument(
                    "BondMorse: D0, alpha and r0 must be finite and positive");
        coeffs_.push_back({D0[t], alpha[t], r0[t], -2 * D0[t] * alpha[t]});
    }
}

void BondMorse::build(const BuildContext& ctx) {
    cache_.flat.reserve(std::size_t{3} * ctx.frame.capacity()
                        * ctx.frame.meta.get(kBondPerAtom));
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void BondMorse::compute(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    if (cache_.stale(ctx)) {
        const md::ResolveView view(ctx);
        const auto counts = f.span(kAtom_num_bond);
        const auto partners = f.span(kAtom_bond_atom);
        const auto types = f.span(kAtom_bond_type);
        cache_.flat.clear();
        cache_.dropped_at_build = 0;
        cache_.rows = 0;
        for (int i = 0; i < view.n_local(); ++i)
            for (int m = 0; m < counts[i]; ++m) {
                const int type = types(i, m);
                if (type < 0
                    || static_cast<std::size_t>(type) >= coeffs_.size()) {
                    cache_.clear();
                    throw std::invalid_argument(
                        "BondMorse: supply a coefficient row for each "
                        "zero-based bond type");
                }
                const int j = view.resolve(partners(i, m));
                if (j < 0) {
                    ++cache_.dropped_at_build;
                    continue;
                }
                cache_.flat.insert(cache_.flat.end(), {i, j, type});
                cache_.rows = std::max({cache_.rows, i + 1, j + 1});
            }
        drops_.dropped += cache_.dropped_at_build;
        cache_.mark_built(ctx);
    }
    cache_.require_complete(ctx, "BondMorse");
    const int n = static_cast<int>(cache_.flat.size() / 3);
    if (!n)
        return;
    const auto* tuples = cache_.flat.data();
    const StorageReal *x = f.span(kAtom_x), *y = f.span(kAtom_y),
                      *z = f.span(kAtom_z);
    md::ForcePass forces(ctx);
    forces.for_each_chunk(
        n, cache_.rows, md::ForcePass::kMinTermsPerThread,
        [tuples](int begin, int end) {
            if (begin == end)
                return std::pair{0, 0};
            // Owners are ordered by row. Partners can lie on either side.
            int lo = tuples[3 * begin], hi = tuples[3 * (end - 1)];
            for (int t = begin; t < end; ++t) {
                lo = std::min(lo, tuples[3 * t + 1]);
                hi = std::max(hi, tuples[3 * t + 1]);
            }
            return std::pair{lo, hi + 1};
        },
        [&](int c, int begin, int end, md::ForceRows rows) {
            double energy = 0;
            md::Voigt6 virial;
            for (int t = begin; t < end; ++t) {
                const int i = tuples[3 * t], j = tuples[3 * t + 1];
                const auto& p = coeffs_[tuples[3 * t + 2]];
                double dx = double(x[i]) - x[j], dy = double(y[i]) - y[j],
                       dz = double(z[i]) - z[j];
                f.box.min_image(dx, dy, dz);
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                const double q = std::exp(-p.alpha * (r - p.r0)), u = 1 - q;
                energy += p.depth * u * u;
                if (r == 0 || (!ctx.forces_requested && !ctx.stress_requested))
                    continue;
                const double scale = p.prefactor * u * q / r;
                const double fx = scale * dx, fy = scale * dy, fz = scale * dz;
                if (ctx.forces_requested) {
                    rows.fx[i] += fx;
                    rows.fx[j] -= fx;
                    rows.fy[i] += fy;
                    rows.fy[j] -= fy;
                    rows.fz[i] += fz;
                    rows.fz[j] -= fz;
                }
                if (ctx.stress_requested)
                    virial.add_pair(dx, dy, dz, fx, fy, fz);
            }
            forces.store(c, energy, virial);
        });
    const double energy = forces.energy();
    f.meta.get(kEnergy) += energy;
    f.meta.get(kEnergyBond) += energy;
    if (ctx.stress_requested)
        forces.virial().flush_to(f.meta.get(kStress));
    drops_.evaluated += n;
}

void BondMorse::destroy(const DestroyContext&) {
    drops_.report("BondMorse");
    drops_.reset();
    cache_.clear();
}
} // namespace ATV::cpu
