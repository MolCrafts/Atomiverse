/// @brief Bending on two minimum-image legs.
#pragma once
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ATV::cpu::internal
{
// Law<need_gradient>(type, cosine) returns energy and the force
// multiplier q/sin(theta), where q is the signed angular force.
template <class Law>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one parallel loop over the angles, with one law per call
void angle_loop(const LaunchContext& ctx, md::BondedTupleCache& cache, std::size_t types, const char* style, Law law)
{
    auto& f = ctx.frame;
    if (cache.stale(ctx))
    {
        const auto num_angle = f.span(kAtom_num_angle);
        const auto angle_atom = f.span(kAtom_angle_atom);
        const auto angle_type = f.span(kAtom_angle_type);

        const md::ResolveView rv(ctx);
        const int nlocal = rv.n_local();
        const auto slots = f.meta.get(kAnglePerAtom);

        // Layout {i, j, k, type} per angle, j = centre/owner (order i1, i2,
        // i3).
        cache.flat.clear();
        cache.dropped_at_build = 0;
        for (int j = 0; j < nlocal; ++j)
        {
            const int na = num_angle[j];
            if (na < 0 || na > slots)
                throw std::runtime_error(std::string(style) + ": invalid angle count on Frame");
            for (int m = 0; m < na; ++m)
            {
                const int type = angle_type(j, m);
                if (type < 0 || static_cast<std::size_t>(type) >= types)
                {
                    throw std::runtime_error(std::string(style) + ": angle type " + std::to_string(type) +
                                             " outside coefficient tables, supply one entry per "
                                             "zero-based type");
                }
                const int i = rv.resolve(angle_atom(j, 2 * m + 0));
                const int k = rv.resolve(angle_atom(j, 2 * m + 1));
                if (i < 0 || k < 0)
                {
                    ++cache.dropped_at_build;
                    continue;
                }
                if (cache.flat.size() + 4 > cache.flat.capacity())
                {
                    throw std::runtime_error(std::string(style) + ": topology outgrew reserved storage, "
                                                                  "start a new run after expanding the Frame");
                }
                cache.flat.insert(cache.flat.end(), {i, j, k, type});
            }
        }
        cache.mark_built(ctx);
    }
    cache.require_complete(ctx, style);
    const int n_tuples = static_cast<int>(cache.flat.size()) / 4;
    if (n_tuples == 0)
        return;
    const int* __restrict tup = cache.flat.data();
    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);

    md::ForcePass forces(ctx);
    const bool do_force = ctx.forces_requested;
    const bool do_virial = ctx.stress_requested;
    std::atomic<bool> invalid{false};
    auto evaluate = [&]<bool Force, bool Virial> {
        forces.for_each_chunk(n_tuples, [&](int c, int t_begin, int t_end, md::ForceRows tf) {
            double energy_total = 0;
            md::Voigt6 vir_local;

            for (int t = t_begin; t < t_end; ++t)
            {
                const int i = tup[4 * t + 0];
                const int j = tup[4 * t + 1];
                const int k = tup[4 * t + 2];
                const int type = tup[4 * t + 3];

                double d1[3] = {static_cast<double>(x_ptr[i]) - static_cast<double>(x_ptr[j]),
                                static_cast<double>(y_ptr[i]) - static_cast<double>(y_ptr[j]),
                                static_cast<double>(z_ptr[i]) - static_cast<double>(z_ptr[j])};
                f.box.min_image(d1[0], d1[1], d1[2]);
                double d2[3] = {static_cast<double>(x_ptr[k]) - static_cast<double>(x_ptr[j]),
                                static_cast<double>(y_ptr[k]) - static_cast<double>(y_ptr[j]),
                                static_cast<double>(z_ptr[k]) - static_cast<double>(z_ptr[j])};
                f.box.min_image(d2[0], d2[1], d2[2]);

                const double aa = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2];
                const double bb = d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2];
                if (!(aa > 0 && bb > 0))
                {
                    invalid.store(true, std::memory_order_relaxed);
                    continue;
                }
                const double ab = std::sqrt(aa) * std::sqrt(bb);
                const double cosine = std::clamp((d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) / ab, -1., 1.);
                if (!std::isfinite(cosine))
                {
                    invalid.store(true, std::memory_order_relaxed);
                    continue;
                }
                const auto [energy, a] = law.template operator() < Force || Virial > (type, cosine);
                energy_total += energy;
                if constexpr (Force || Virial)
                {
                    // Parallel legs have zero cosine gradient. Test the cross product as well:
                    // the cosine alone can round to ±1 for a small but nonzero bend.
                    if (std::abs(cosine) == 1.0)
                    {
                        const Vec3 u{d1[0], d1[1], d1[2]};
                        const Vec3 v{d2[0], d2[1], d2[2]};
                        const auto normal = u.cross(v);
                        if (normal.x() == 0 && normal.y() == 0 && normal.z() == 0)
                            continue;
                    }
                    double fi[3];
                    double fk[3];
                    const double a11 = a * cosine / aa;
                    const double a22 = a * cosine / bb;
                    const double a12 = -a / ab;
                    for (int l = 0; l < 3; ++l)
                    {
                        fi[l] = a11 * d1[l] + a12 * d2[l];
                        fk[l] = a22 * d2[l] + a12 * d1[l];
                    }
                    if constexpr (Force)
                    {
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
                    if constexpr (Virial)
                    {
                        vir_local.add_pair(d1[0], d1[1], d1[2], fi[0], fi[1], fi[2]);
                        vir_local.add_pair(d2[0], d2[1], d2[2], fk[0], fk[1], fk[2]);
                    }
                }
            }
            forces.store(c, energy_total, vir_local);
        });
    };
    if (do_force && do_virial)
    {
        evaluate.template operator()<true, true>();
    }
    else if (do_force)
    {
        evaluate.template operator()<true, false>();
    }
    else if (do_virial)
    {
        evaluate.template operator()<false, true>();
    }
    else
    {
        evaluate.template operator()<false, false>();
    }
    if (invalid.load(std::memory_order_relaxed))
        throw std::runtime_error(std::string(style) + ": zero-length or invalid minimum-image angle leg");
    const double energy_total = forces.energy();

    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyAngle) += energy_total;
    if (do_virial)
        forces.virial().flush_to(f.meta.get(kStress));
}
} // namespace ATV::cpu::internal
