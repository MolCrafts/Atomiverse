/// @file cpu/potentials/bond_fene_expand.cpp
#include "atomiverse/cpu/potentials/bond_fene_expand.h"
#include "atomiverse/cpu/frame/box_simd.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include <algorithm>
#include <spdlog/spdlog.h>

#include <atomic>
#include <cmath>
#include <stdexcept>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV::cpu {

BondFeneExpand::BondFeneExpand(std::vector<double> K, std::vector<double> R0,
                               std::vector<double> epsilon,
                               std::vector<double> sigma,
                               std::vector<double> delta) {
    const auto n = K.size();
    if (!n || R0.size() != n || epsilon.size() != n || sigma.size() != n
        || delta.size() != n)
        throw std::invalid_argument(
            "BondFeneExpand: provide equal nonempty vectors by bond type");
    coeffs_.reserve(n);
    for (std::size_t t = 0; t < n; ++t) {
        if (!(K[t] > 0 && R0[t] > 0 && epsilon[t] >= 0 && sigma[t] > 0)
            || !std::isfinite(K[t]) || !std::isfinite(R0[t])
            || !std::isfinite(epsilon[t]) || !std::isfinite(sigma[t])
            || !std::isfinite(delta[t]))
            throw std::invalid_argument(
                "BondFeneExpand: require finite coefficients, K, R0, sigma > 0 "
                "and epsilon >= 0");
        const double r02 = R0[t] * R0[t], sigma2 = sigma[t] * sigma[t];
        coeffs_.push_back({K[t], 1 / r02, -0.5 * K[t] * r02, sigma2,
                           std::cbrt(2.0) * sigma2, 4 * epsilon[t], delta[t],
                           2 * R0[t]});
    }
}

void BondFeneExpand::build(const BuildContext& ctx) {
    cache_.flat.reserve(3 * static_cast<std::size_t>(ctx.frame.capacity())
                        * ctx.frame.meta.get(kBondPerAtom));
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(n_threads, ctx.frame.capacity());
}

void BondFeneExpand::compute(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    if (cache_.stale(ctx)) {
        const auto num_bond = f.span(kAtom_num_bond);
        const auto bond_atom = f.span(kAtom_bond_atom);
        const auto bond_type = f.span(kAtom_bond_type);

        const md::ResolveView rv(ctx);

        cache_.flat.clear();
        cache_.rows = 0;
        cache_.dropped_at_build = 0;
        for (int i = 0; i < rv.n_local(); ++i) {
            const int nb = num_bond[i];
            for (int m = 0; m < nb; ++m) {
                const int j = rv.resolve(bond_atom(i, m));
                if (j < 0) {
                    ++cache_.dropped_at_build;
                    continue;
                }
                const int type = bond_type(i, m);
                if (type < 0
                    || static_cast<std::size_t>(type) >= coeffs_.size())
                    throw std::runtime_error(
                        "BondFeneExpand: bond type out of range");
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

    std::atomic<bool> invalid{false}, overstretched{false}, clamped{false};

    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);

    // Each chunk keeps its own energy and virial and stores them once;
    // ForcePass sums the chunks in order (deterministic per thread count).
    md::ForcePass forces(ctx);
    forces.for_each_chunk(
        n_tuples, cache_.rows, md::ForcePass::kMinTermsPerThread,
        [&](int, int) { return std::pair{0, cache_.rows}; },
        [&](int c, int t_begin, int t_end, md::ForceRows tf) {
            double energy_total = 0;
            md::Voigt6 vir_local;

            using Batch = xsimd::batch<double>;
            constexpr int width = Batch::size;
            Batch energy(0.);
            Batch virial[6] = {Batch(0.), Batch(0.), Batch(0.),
                               Batch(0.), Batch(0.), Batch(0.)};
            for (int t = t_begin; t < t_end; ++t) {
                const int i = tup[3 * t + 0];
                const int j = tup[3 * t + 1];
                const int type = tup[3 * t + 2];
                const auto& a = coeffs_[type];
                // Consecutive rows on both sides permit vector loads and
                // updates. Check every tuple, including its type, before use.
                if (f.box.is_orthorhombic() && t_end - t >= width) {
                    int lane = 1;
                    for (; lane < width; ++lane) {
                        const int* next = tup + 3 * (t + lane);
                        if (next[0] != i + lane || next[1] != j + lane
                            || next[2] != type)
                            break;
                    }
                    if (lane == width) {
                        auto displacement = [&](const StorageReal* p) {
                            return Batch::load_unaligned(p + i)
                                   - Batch::load_unaligned(p + j);
                        };
                        Batch dx = displacement(x_ptr),
                              dy = displacement(y_ptr),
                              dz = displacement(z_ptr);
                        f.box.min_image_batch(dx, dy, dz);
                        const Batch r =
                            xsimd::sqrt(dx * dx + dy * dy + dz * dz);
                        const Batch s = r - a.delta;
                        const Batch s2 = s * s;
                        const Batch q = 1. - s2 * a.inv_r02;
                        // Leave warnings and all singular inputs to the scalar path.
                        if (xsimd::all((r > 0.) & (s != 0.) & (q >= 0.1)
                                       & (xsimd::abs(s) < a.max_extension))) {
                            energy += a.spring * xsimd::log(q);
                            Batch radial = -a.k * s / q;
                            if (a.four_eps != 0) {
                                const auto active = s2 < a.cutoff2;
                                const Batch ratio = xsimd::select(
                                    active, a.sigma2 / s2, Batch(0.));
                                const Batch b = ratio * ratio * ratio;
                                energy += xsimd::select(
                                    active, a.four_eps * (b * (b - 1.) + 0.25),
                                    Batch(0.));
                                radial += 12. * a.four_eps * b * (b - 0.5) / s;
                            }
                            const Batch factor = radial / r;
                            const Batch fx = factor * dx, fy = factor * dy,
                                        fz = factor * dz;
                            if (ctx.forces_requested) {
                                auto apply = [&](double* p, Batch force) {
                                    (Batch::load_unaligned(p + i) + force)
                                        .store_unaligned(p + i);
                                    // Adjacent bonds can share an endpoint.
                                    (Batch::load_unaligned(p + j) - force)
                                        .store_unaligned(p + j);
                                };
                                apply(tf.fx, fx);
                                apply(tf.fy, fy);
                                apply(tf.fz, fz);
                            }
                            if (ctx.stress_requested) {
                                virial[0] += dx * fx;
                                virial[1] += dy * fy;
                                virial[2] += dz * fz;
                                virial[3] += dx * fy;
                                virial[4] += dx * fz;
                                virial[5] += dy * fz;
                            }
                            t += width - 1;
                            continue;
                        }
                    }
                }
                double dx = x_ptr[i] - x_ptr[j];
                double dy = y_ptr[i] - y_ptr[j];
                double dz = z_ptr[i] - z_ptr[j];
                f.box.min_image(dx, dy, dz);

                const double r2 = dx * dx + dy * dy + dz * dz;
                const double r = std::sqrt(r2);
                const double s = r - a.delta;
                if (!std::isfinite(r) || r == 0 || s == 0) {
                    invalid.store(true, std::memory_order_relaxed);
                    continue;
                }
                // The rounded reciprocal of R0² can put q above -3 at equality.
                if (std::abs(s) >= a.max_extension) {
                    overstretched.store(true, std::memory_order_relaxed);
                    continue;
                }
                const double s2 = s * s;
                double q = 1 - s2 * a.inv_r02;
                if (q < 0.1) {
                    clamped.store(true, std::memory_order_relaxed);
                    q = 0.1;
                }
                energy_total += a.spring * std::log(q);
                double radial = -a.k * s / q;
                if (a.four_eps != 0 && s2 < a.cutoff2) {
                    const double ratio = a.sigma2 / s2;
                    const double b = ratio * ratio * ratio;
                    energy_total += a.four_eps * (b * (b - 1) + 0.25);
                    radial += 12 * a.four_eps * b * (b - 0.5) / s;
                }
                // The signed radial derivative projects onto the physical bond.
                const double fpair = radial / r;

                const double fx_val = fpair * dx;
                const double fy_val = fpair * dy;
                const double fz_val = fpair * dz;

                if (ctx.forces_requested) {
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
                for (int k = 0; k < 6; ++k)
                    vir_local.v[k] += xsimd::reduce_add(virial[k]);
            forces.store(c, energy_total, vir_local);
        });

    if (invalid)
        throw std::runtime_error(
            "BondFeneExpand: require finite r > 0 and r != delta");
    if (overstretched)
        throw std::runtime_error(
            "BondFeneExpand: overstretched bond (q <= -3)");
    if (clamped)
        spdlog::warn("BondFeneExpand: stretched bond, clamping q to 0.1");

    const double energy_total = forces.energy();
    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyBond) += energy_total;
    if (ctx.stress_requested)
        forces.virial().flush_to(f.meta.get(kStress));
}

void BondFeneExpand::destroy(const DestroyContext&) { cache_.clear(); }

} // namespace ATV::cpu
