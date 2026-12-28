#include "atomiverse/cpu/potentials/bond_morse.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/resolve_view.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu
{

BondMorse::BondMorse(std::vector<double> D0, std::vector<double> alpha, std::vector<double> r0)
{
    if (D0.empty() || D0.size() != alpha.size() || D0.size() != r0.size())
        throw std::invalid_argument("BondMorse: supply matching nonempty D0, alpha and r0 tables");
    coeffs_.reserve(D0.size());
    for (std::size_t t = 0; t < D0.size(); ++t)
    {
        for (double value : {D0[t], alpha[t], r0[t]})
        {
            if (!std::isfinite(value) || value <= 0)
                throw std::invalid_argument("BondMorse: D0, alpha and r0 must be finite and positive");
        }
        coeffs_.push_back({D0[t], alpha[t], r0[t], -2 * D0[t] * alpha[t]});
    }
}

void BondMorse::build(const BuildContext& ctx)
{
    cache_.flat.reserve(std::size_t{3} * ctx.frame.capacity() * ctx.frame.meta.get(kBondPerAtom));
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one hot loop over the bonds
void BondMorse::launch(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    if (cache_.stale(ctx))
    {
        const md::ResolveView view(ctx);
        const auto counts = f.span(kAtom_num_bond);
        // Validate every owner before replacing the cached tuples.
        const auto slots = f.meta.get(kBondPerAtom);
        for (int i = 0; i < view.n_local(); ++i)
        {
            const int count = counts[i];
            if (count < 0 || count > slots)
            {
                throw std::runtime_error("BondMorse: invalid bond count " + std::to_string(count) + " on row " +
                                         std::to_string(i) + ", expected [0, " + std::to_string(slots) + "]");
            }
        }
        const auto partners = f.span(kAtom_bond_atom);
        const auto types = f.span(kAtom_bond_type);
        cache_.flat.clear();
        cache_.dropped_at_build = 0;
        cache_.rows = 0;
        for (int i = 0; i < view.n_local(); ++i)
        {
            for (int m = 0; m < counts[i]; ++m)
            {
                const int type = types(i, m);
                if (type < 0 || static_cast<std::size_t>(type) >= coeffs_.size())
                {
                    cache_.clear();
                    throw std::invalid_argument("BondMorse: supply a coefficient row for each "
                                                "zero-based bond type");
                }
                const int j = view.resolve(partners(i, m));
                if (j < 0)
                {
                    ++cache_.dropped_at_build;
                    continue;
                }
                if (cache_.flat.size() + 3 > cache_.flat.capacity())
                {
                    throw std::runtime_error("BondMorse: topology outgrew reserved storage, "
                                             "start a new run after expanding the Frame");
                }
                cache_.flat.insert(cache_.flat.end(), {i, j, type});
                cache_.rows = std::max({cache_.rows, i + 1, j + 1});
            }
        }
        cache_.mark_built(ctx);
    }
    cache_.require_complete(ctx, "BondMorse");
    const int n = static_cast<int>(cache_.flat.size() / 3);
    if (!n)
        return;
    const auto* tuples = cache_.flat.data();
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
    md::ForcePass forces(ctx);
    forces.for_each_chunk(
        n, cache_.rows, md::ForcePass::kMinTermsPerThread,
        [tuples](int begin, int end) {
            if (begin == end)
                return std::pair{0, 0};
            // Owners are ordered by row. Partners can lie on either side.
            int lo = tuples[3 * std::ptrdiff_t{begin}];
            int hi = tuples[3 * (std::ptrdiff_t{end} - 1)];
            for (int t = begin; t < end; ++t)
            {
                lo = std::min(lo, tuples[3 * t + 1]);
                hi = std::max(hi, tuples[3 * t + 1]);
            }
            return std::pair{lo, hi + 1};
        },
        [&](int c, int begin, int end, md::ForceRows rows) {
            md::Voigt6 virial;
            const bool force = ctx.forces_requested;
            const bool stress = ctx.stress_requested;
            const auto scatter = [&](int i, int j, double dx, double dy, double dz, double scale) {
                const double fx = scale * dx;
                const double fy = scale * dy;
                const double fz = scale * dz;
                if (force)
                {
                    rows.fx[i] += fx;
                    rows.fx[j] -= fx;
                    rows.fy[i] += fy;
                    rows.fy[j] -= fy;
                    rows.fz[i] += fz;
                    rows.fz[j] -= fz;
                }
                if (stress)
                    virial.add_pair(dx, dy, dz, fx, fy, fz);
            };
            // Keep images and shared-endpoint updates in tuple order. Batch
            // the independent square roots, exponentials and divisions.
            using B = xsimd::batch<double>;
            constexpr int W = B::size;
            int t = begin;
            B sum(0.);
            for (; end - t >= W; t += W)
            {
                alignas(64) double dx[W];
                alignas(64) double dy[W];
                alignas(64) double dz[W];
                alignas(64) double depth[W];
                alignas(64) double alpha[W];
                alignas(64) double r0[W];
                alignas(64) double prefactor[W];
                alignas(64) double scale[W];
                for (int k = 0; k < W; ++k)
                {
                    const auto* bond = tuples + 3 * (std::ptrdiff_t{t} + k);
                    const int i = bond[0];
                    const int j = bond[1];
                    const auto& p = coeffs_[bond[2]];
                    dx[k] = static_cast<double>(x[i]) - x[j];
                    dy[k] = static_cast<double>(y[i]) - y[j];
                    dz[k] = static_cast<double>(z[i]) - z[j];
                    f.box.min_image(dx[k], dy[k], dz[k]);
                    depth[k] = p.depth;
                    alpha[k] = p.alpha;
                    r0[k] = p.r0;
                    prefactor[k] = p.prefactor;
                }
                const B bx = B::load_aligned(dx);
                const B by = B::load_aligned(dy);
                const B bz = B::load_aligned(dz);
                const B r = xsimd::sqrt(bx * bx + by * by + bz * bz);
                const B q = xsimd::exp(-B::load_aligned(alpha) * (r - B::load_aligned(r0)));
                const B u = B(1.) - q;
                sum += B::load_aligned(depth) * u * u;
                if (!force && !stress)
                    continue;
                const auto overlap = r == B(0.);
                const B denom = xsimd::select(overlap, B(1.), r);
                xsimd::select(overlap, B(0.), B::load_aligned(prefactor) * u * q / denom).store_aligned(scale);
                for (int k = 0; k < W; ++k)
                {
                    const auto* bond = tuples + 3 * (std::ptrdiff_t{t} + k);
                    scatter(bond[0], bond[1], dx[k], dy[k], dz[k], scale[k]);
                }
            }
            double energy = xsimd::reduce_add(sum);
            for (; t < end; ++t)
            {
                const int i = tuples[3 * std::ptrdiff_t{t}];
                const int j = tuples[3 * t + 1];
                const auto& p = coeffs_[tuples[3 * t + 2]];
                double dx = static_cast<double>(x[i]) - x[j];
                double dy = static_cast<double>(y[i]) - y[j];
                double dz = static_cast<double>(z[i]) - z[j];
                f.box.min_image(dx, dy, dz);
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                const double q = std::exp(-p.alpha * (r - p.r0));
                const double u = 1 - q;
                energy += p.depth * u * u;
                if (r != 0 && (force || stress))
                    scatter(i, j, dx, dy, dz, p.prefactor * u * q / r);
            }
            forces.store(c, energy, virial);
        });
    const double energy = forces.energy();
    f.meta.get(kEnergy) += energy;
    f.meta.get(kEnergyBond) += energy;
    if (ctx.stress_requested)
        forces.virial().flush_to(f.meta.get(kStress));
}

void BondMorse::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
