/// @file cpu/potentials/bond_fene_expand.cpp
#include "atomiverse/cpu/potentials/bond_fene_expand.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/box_simd.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{

BondFeneExpand::BondFeneExpand(const std::vector<double>& K, const std::vector<double>& R0,
                               const std::vector<double>& epsilon, const std::vector<double>& sigma)
    : BondFeneExpand(K, R0, epsilon, sigma, std::vector<double>(K.size(), 0.))
{
}

BondFeneExpand::BondFeneExpand(const std::vector<double>& K, const std::vector<double>& R0,
                               const std::vector<double>& epsilon, const std::vector<double>& sigma,
                               const std::vector<double>& delta)
{
    ATV::internal::prepare_fene_expand(coeffs_, K, R0, epsilon, sigma, delta);
}

void BondFeneExpand::build(const BuildContext& ctx)
{
    cache_.flat.reserve(3 * static_cast<std::size_t>(ctx.frame.capacity()) * ctx.frame.meta.get(kBondPerAtom));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one hot loop over the bonds
void BondFeneExpand::compute(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    if (cache_.stale(ctx))
    {
        const auto num_bond = f.span(kAtom_num_bond);
        const auto bond_atom = f.span(kAtom_bond_atom);
        const auto bond_type = f.span(kAtom_bond_type);

        const md::ResolveView rv(ctx);

        cache_.flat.clear();
        cache_.rows = 0;
        cache_.dropped_at_build = 0;
        for (int i = 0; i < rv.n_local(); ++i)
        {
            const int nb = num_bond[i];
            for (int m = 0; m < nb; ++m)
            {
                const int j = rv.resolve(bond_atom(i, m));
                if (j < 0)
                {
                    ++cache_.dropped_at_build;
                    continue;
                }
                const int type = bond_type(i, m);
                if (type < 0 || static_cast<std::size_t>(type) >= coeffs_.size())
                    throw std::runtime_error("BondFeneExpand: bond type out of range");
                cache_.rows = std::max(cache_.rows, 1 + std::max(i, j));
                cache_.flat.push_back(i);
                cache_.flat.push_back(j);
                cache_.flat.push_back(type);
            }
        }
        cache_.mark_built(ctx);
    }
    cache_.require_complete(ctx, "BondFeneExpand");
    const int n_tuples = static_cast<int>(cache_.flat.size()) / 3;
    if (n_tuples == 0)
        return;
    const int* __restrict tup = cache_.flat.data();

    std::atomic<bool> invalid{false};
    std::atomic<bool> overstretched{false};
    std::atomic<bool> clamped{false};

    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);

    // Each chunk keeps its own energy and virial and stores them once;
    // ForcePass sums the chunks in order (deterministic per thread count).
    md::ForcePass forces(ctx);
    forces.for_each_chunk(
        n_tuples, cache_.rows, md::ForcePass::kMinTermsPerThread, [&](int, int) { return std::pair{0, cache_.rows}; },
        [&](int c, int t_begin, int t_end, md::ForceRows tf) {
            double energy_total = 0;
            md::Voigt6 vir_local;

            using Batch = xsimd::batch<double>;
            constexpr int width = Batch::size;
            Batch energy(0.);
            Batch virial[6] = {Batch(0.), Batch(0.), Batch(0.), Batch(0.), Batch(0.), Batch(0.)};
            // Consecutive rows on both sides permit vector loads and
            // updates. Check every tuple, including its type, before use.
            auto try_batch = [&](int t, int i, int j, int type) {
                for (int lane = 1; lane < width; ++lane)
                {
                    const int* next = tup + 3 * (std::ptrdiff_t{t} + lane);
                    if (next[0] != i + lane || next[1] != j + lane || next[2] != type)
                        return false;
                }
                const auto& a = coeffs_[type];
                auto displacement = [&](const StorageReal* p) {
                    return Batch::load_unaligned(p + i) - Batch::load_unaligned(p + j);
                };
                Batch dx = displacement(x_ptr);
                Batch dy = displacement(y_ptr);
                Batch dz = displacement(z_ptr);
                f.box.min_image_batch(dx, dy, dz);
                const Batch r2 = dx * dx + dy * dy + dz * dz;
                Batch s2 = r2;
                Batch projection(1.);
                if (a.delta != 0)
                {
                    if (!xsimd::all(r2 > 0.))
                        return false;
                    const Batch r = xsimd::sqrt(r2);
                    const Batch s = r - a.delta;
                    s2 = s * s;
                    projection = s / r;
                }
                const Batch q = 1. - s2 * a.inv_r02;
                // Leave warnings and all singular inputs to the scalar path.
                if (!xsimd::all((s2 > 0.) & (q >= 0.1)))
                    return false;
                energy += a.spring * xsimd::log(q);
                Batch factor = -a.k / q;
                if (a.four_eps != 0)
                {
                    const auto active = s2 < a.cutoff2;
                    const Batch inv = xsimd::select(active, 1. / s2, Batch(0.));
                    const Batch ratio = a.sigma2 * inv;
                    const Batch b = ratio * ratio * ratio;
                    energy += xsimd::select(active, a.four_eps * (b * (b - 1.) + 0.25), Batch(0.));
                    factor += 12. * a.four_eps * b * (b - 0.5) * inv;
                }
                factor *= projection;
                const Batch fx = factor * dx;
                const Batch fy = factor * dy;
                const Batch fz = factor * dz;
                if (ctx.forces_requested)
                {
                    auto apply = [&](double* p, Batch force) {
                        (Batch::load_unaligned(p + i) + force).store_unaligned(p + i);
                        // Adjacent bonds can share an endpoint.
                        (Batch::load_unaligned(p + j) - force).store_unaligned(p + j);
                    };
                    apply(tf.fx, fx);
                    apply(tf.fy, fy);
                    apply(tf.fz, fz);
                }
                // Keep SIMD reductions unconditional (see PairLJCut).
                virial[0] += dx * fx;
                virial[1] += dy * fy;
                virial[2] += dz * fz;
                virial[3] += dx * fy;
                virial[4] += dx * fz;
                virial[5] += dy * fz;
                return true;
            };

            for (int t = t_begin; t < t_end; ++t)
            {
                const int i = tup[3 * t + 0];
                const int j = tup[3 * t + 1];
                const int type = tup[3 * t + 2];
                if (f.box.is_orthorhombic() && t_end - t >= width && try_batch(t, i, j, type))
                {
                    t += width - 1;
                    continue;
                }
                const auto& a = coeffs_[type];
                double dx = x_ptr[i] - x_ptr[j];
                double dy = y_ptr[i] - y_ptr[j];
                double dz = z_ptr[i] - z_ptr[j];
                f.box.min_image(dx, dy, dz);

                const double r2 = dx * dx + dy * dy + dz * dz;
                // At zero offset, -2 dU/d(r²) is already the Cartesian multiplier.
                // With a signed offset the chain rule adds a factor s/r.
                if (!std::isfinite(r2) || r2 == 0)
                {
                    invalid.store(true, std::memory_order_relaxed);
                    continue;
                }
                double s2 = r2;
                double projection = 1;
                if (a.delta != 0)
                {
                    const double r = std::sqrt(r2);
                    const double s = r - a.delta;
                    if (s == 0)
                    {
                        invalid.store(true, std::memory_order_relaxed);
                        continue;
                    }
                    s2 = s * s;
                    projection = s / r;
                }
                // The rounded reciprocal of R0² can put q above -3 at equality.
                if (s2 >= a.max_extension * a.max_extension)
                {
                    overstretched.store(true, std::memory_order_relaxed);
                    continue;
                }
                double q = 1 - s2 * a.inv_r02;
                if (q < 0.1)
                {
                    clamped.store(true, std::memory_order_relaxed);
                    q = 0.1;
                }
                energy_total += a.spring * std::log(q);
                double fpair = -a.k / q;
                if (a.four_eps != 0 && s2 < a.cutoff2)
                {
                    const double inv = 1 / s2;
                    const double ratio = a.sigma2 * inv;
                    const double b = ratio * ratio * ratio;
                    energy_total += a.four_eps * (b * (b - 1) + 0.25);
                    fpair += 12 * a.four_eps * b * (b - 0.5) * inv;
                }
                fpair *= projection;

                const double fx_val = fpair * dx;
                const double fy_val = fpair * dy;
                const double fz_val = fpair * dz;

                if (ctx.forces_requested)
                {
                    tf.fx[i] += fx_val;
                    tf.fx[j] -= fx_val;
                    tf.fy[i] += fy_val;
                    tf.fy[j] -= fy_val;
                    tf.fz[i] += fz_val;
                    tf.fz[j] -= fz_val;
                }

                if (ctx.stress_requested)
                    vir_local.add_pair(dx, dy, dz, fx_val, fy_val, fz_val);
            }
            energy_total += xsimd::reduce_add(energy);
            if (ctx.stress_requested)
            {
                for (int k = 0; k < 6; ++k)
                    vir_local.v[k] += xsimd::reduce_add(virial[k]);
            }
            forces.store(c, energy_total, vir_local);
        });

    if (invalid)
        throw std::runtime_error("BondFeneExpand: require finite r > 0 and r != delta");
    if (overstretched)
        throw std::runtime_error("BondFeneExpand: overstretched bond (q <= -3)");
    if (clamped)
        ATV_WARN("BondFeneExpand: stretched bond, clamping q to 0.1");

    const double energy_total = forces.energy();
    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyBond) += energy_total;
    if (ctx.stress_requested)
        forces.virial().flush_to(f.meta.get(kStress));
}

void BondFeneExpand::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }

} // namespace ATV::cpu
