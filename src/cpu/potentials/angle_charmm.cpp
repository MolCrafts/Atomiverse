/// @brief CHARMM angle and Urey–Bradley spring.
/// Port of LAMMPS src/MOLECULE/angle_charmm.cpp and src/angle.cpp
/// (e8c4c278a8). Copyright (2003) Sandia Corporation. GNU GPL.
#include "atomiverse/cpu/potentials/angle_charmm.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV {
namespace cpu {

AngleCharmm::AngleCharmm(std::vector<double> K, std::vector<double> theta0,
                         std::vector<double> Kub, std::vector<double> r0)
    : K_(std::move(K)), theta0_(std::move(theta0)), Kub_(std::move(Kub)),
      r0_(std::move(r0)) {
    for (const auto* table : {&K_, &theta0_, &Kub_, &r0_}) {
        if (table->empty() || table->size() != K_.size())
            throw std::invalid_argument(
                "AngleCharmm: supply four nonempty tables of equal length");
        for (double x : *table)
            if (!std::isfinite(x))
                throw std::invalid_argument(
                    "AngleCharmm: coefficients must be finite");
    }
    for (double k : K_)
        bend_ |= k != 0;
    for (double k : Kub_)
        ub_ |= k != 0;
}

void AngleCharmm::build(const BuildContext& ctx) {
    cache_.flat.reserve(4ULL * ctx.frame.capacity()
                        * ctx.frame.meta.get(kAnglePerAtom));
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(n_threads, ctx.frame.capacity());
}

void AngleCharmm::compute(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    if (cache_.stale(ctx)) {
        const auto num_angle = f.span(kAtom_num_angle);
        const auto angle_atom = f.span(kAtom_angle_atom);
        const auto angle_type = f.span(kAtom_angle_type);

        const md::ResolveView rv(ctx);
        const int nlocal = rv.n_local();
        const auto slots = f.meta.get(kAnglePerAtom);

        // Layout {i, j, k, type} per angle, j = centre/owner (LAMMPS anglelist
        // order i1, i2, i3).
        cache_.flat.clear();
        cache_.dropped_at_build = 0;
        for (int j = 0; j < nlocal; ++j) {
            const int na = num_angle[j];
            if (na < 0 || na > slots)
                throw std::runtime_error(
                    "AngleCharmm: invalid angle count on Frame");
            for (int m = 0; m < na; ++m) {
                const int type = angle_type(j, m);
                if (type < 0 || static_cast<std::size_t>(type) >= K_.size())
                    throw std::runtime_error("AngleCharmm: angle type "
                                             + std::to_string(type)
                                             + " outside coefficient tables");
                const int i = rv.resolve(angle_atom(j, 2 * m + 0));
                const int k = rv.resolve(angle_atom(j, 2 * m + 1));
                if (i < 0 || k < 0) {
                    ++cache_.dropped_at_build;
                    continue;
                }
                if (cache_.flat.size() + 4 > cache_.flat.capacity())
                    throw std::runtime_error(
                        "AngleCharmm: topology outgrew reserved storage, "
                        "start a new run after expanding the Frame");
                cache_.flat.push_back(i);
                cache_.flat.push_back(j);
                cache_.flat.push_back(k);
                cache_.flat.push_back(type);
            }
        }
        cache_.mark_built(ctx);
        drops_.dropped += cache_.dropped_at_build;
    }
    cache_.require_complete(ctx, "AngleCharmm");
    const int n_tuples = static_cast<int>(cache_.flat.size()) / 4;
    if (n_tuples == 0)
        return;
    const int* __restrict tup = cache_.flat.data();
    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);

    md::ForcePass forces(ctx);
    const bool do_force = ctx.forces_requested;
    const bool do_virial = ctx.stress_requested;

    // Each chunk keeps its own energy and virial and stores them once;
    // ForcePass sums the chunks in order (deterministic per thread count).
    auto evaluate = [&]<bool Bend, bool UB>() {
        forces.for_each_chunk(n_tuples, [&](int c, int t_begin, int t_end,
                                            md::ForceRows tf) {
            double energy_total = 0;
            md::Voigt6 vir_local;

            for (int t = t_begin; t < t_end; ++t) {
                const int i = tup[4 * t + 0];
                const int j = tup[4 * t + 1];
                const int k = tup[4 * t + 2];
                const int type = tup[4 * t + 3];

                double d1[3] = {double(x_ptr[i]) - double(x_ptr[j]),
                                double(y_ptr[i]) - double(y_ptr[j]),
                                double(z_ptr[i]) - double(z_ptr[j])};
                f.box.min_image(d1[0], d1[1], d1[2]);
                double d2[3] = {double(x_ptr[k]) - double(x_ptr[j]),
                                double(y_ptr[k]) - double(y_ptr[j]),
                                double(z_ptr[k]) - double(z_ptr[j])};
                f.box.min_image(d2[0], d2[1], d2[2]);

                double fi[3] = {}, fk[3] = {};
                if constexpr (Bend) {
                    const double aa =
                        d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2];
                    const double bb =
                        d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2];
                    const double ab = std::sqrt(aa) * std::sqrt(bb);
                    const double cosine = std::clamp(
                        (d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) / ab,
                        -1., 1.);
                    const double delta = std::acos(cosine) - theta0_[type];
                    const double kd = K_[type] * delta;
                    energy_total += kd * delta;
                    if (do_force || do_virial) {
                        const double a =
                            -2 * kd
                            / std::max(0.001, std::sqrt(1 - cosine * cosine));
                        const double a11 = a * cosine / aa,
                                     a22 = a * cosine / bb, a12 = -a / ab;
                        for (int l = 0; l < 3; ++l) {
                            fi[l] = a11 * d1[l] + a12 * d2[l];
                            fk[l] = a22 * d2[l] + a12 * d1[l];
                        }
                    }
                }
                if constexpr (UB) {
                    // Keep the same molecular image even beyond half a box.
                    const double d[] = {d2[0] - d1[0], d2[1] - d1[1],
                                        d2[2] - d1[2]};
                    const double r =
                        std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                    const double dr = r - r0_[type], kd = Kub_[type] * dr;
                    energy_total += kd * dr;
                    if (do_force || do_virial) {
                        const double q = r > 0 ? -2 * kd / r : 0;
                        for (int l = 0; l < 3; ++l) {
                            fi[l] -= q * d[l];
                            fk[l] += q * d[l];
                        }
                    }
                }
                if (do_force) {
                    tf.fx[i] += fi[0];
                    tf.fy[i] += fi[1];
                    tf.fz[i] += fi[2];
                    tf.fx[k] += fk[0];
                    tf.fy[k] += fk[1];
                    tf.fz[k] += fk[2];
                    tf.fx[j] -= fi[0] + fk[0];
                    tf.fy[j] -= fi[1] + fk[1];
                    tf.fz[j] -= fi[2] + fk[2];
                }
                if (do_virial) {
                    vir_local.add_pair(d1[0], d1[1], d1[2], fi[0], fi[1],
                                       fi[2]);
                    vir_local.add_pair(d2[0], d2[1], d2[2], fk[0], fk[1],
                                       fk[2]);
                }
            }
            forces.store(c, energy_total, vir_local);
        });
    };
    if (bend_ && ub_)
        evaluate.operator()<true, true>();
    else if (bend_)
        evaluate.operator()<true, false>();
    else if (ub_)
        evaluate.operator()<false, true>();
    else
        return;
    const double energy_total = forces.energy();
    const md::Voigt6 vir = forces.virial();

    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyAngle) += energy_total;
    if (do_virial)
        vir.flush_to(f.meta.get(kStress));

    drops_.evaluated += static_cast<std::uint64_t>(n_tuples);
}

void AngleCharmm::destroy(const DestroyContext& /*ctx*/) {
    drops_.report("AngleCharmm");
    drops_.reset();
    cache_.clear();
}

} // namespace cpu
} // namespace ATV
