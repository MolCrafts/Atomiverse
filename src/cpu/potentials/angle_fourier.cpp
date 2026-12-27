/// @brief Fourier bending on two minimum-image legs.
/// Port of LAMMPS src/EXTRA-MOLECULE/angle_fourier.cpp and src/angle.cpp
/// (c7ae612a9497437412cb787b78769570f48653dd). Copyright (2003) Sandia Corporation. GNU GPL.
#include "atomiverse/cpu/potentials/angle_fourier.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ATV {
namespace cpu {

AngleFourier::AngleFourier(const std::vector<double>& K,
                           const std::vector<double>& C0,
                           const std::vector<double>& C1,
                           const std::vector<double>& C2) {
    if (K.empty() || C0.size() != K.size() || C1.size() != K.size()
        || C2.size() != K.size())
        throw std::invalid_argument(
            "AngleFourier: supply four nonempty tables of equal length");
    coeffs_.reserve(K.size());
    for (std::size_t t = 0; t < K.size(); ++t) {
        if (!std::isfinite(K[t]) || !std::isfinite(C0[t])
            || !std::isfinite(C1[t]) || !std::isfinite(C2[t]))
            throw std::invalid_argument(
                "AngleFourier: coefficients must be finite");
        coeffs_.push_back({K[t], C0[t], C1[t], C2[t]});
    }
}

void AngleFourier::build(const BuildContext& ctx) {
    cache_.flat.reserve(4ULL * ctx.frame.capacity()
                        * ctx.frame.meta.get(kAnglePerAtom));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void AngleFourier::launch(const LaunchContext& ctx) {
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
                    "AngleFourier: invalid angle count on Frame");
            for (int m = 0; m < na; ++m) {
                const int type = angle_type(j, m);
                if (type < 0
                    || static_cast<std::size_t>(type) >= coeffs_.size())
                    throw std::runtime_error(
                        "AngleFourier: angle type " + std::to_string(type)
                        + " outside coefficient tables, supply one entry per "
                          "zero-based type");
                const int i = rv.resolve(angle_atom(j, 2 * m + 0));
                const int k = rv.resolve(angle_atom(j, 2 * m + 1));
                if (i < 0 || k < 0) {
                    ++cache_.dropped_at_build;
                    continue;
                }
                if (cache_.flat.size() + 4 > cache_.flat.capacity())
                    throw std::runtime_error(
                        "AngleFourier: topology outgrew reserved storage, "
                        "start a new run after expanding the Frame");
                cache_.flat.insert(cache_.flat.end(), {i, j, k, type});
            }
        }
        cache_.mark_built(ctx);
        drops_.dropped += cache_.dropped_at_build;
    }
    cache_.require_complete(ctx, "AngleFourier");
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
    std::atomic<bool> invalid{false};
    auto evaluate = [&]<bool Force, bool Virial>() {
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

                const double aa = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2];
                const double bb = d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2];
                if (aa == 0 || bb == 0) {
                    invalid.store(true, std::memory_order_relaxed);
                    continue;
                }
                const double ab = std::sqrt(aa) * std::sqrt(bb);
                const double cosine = std::clamp(
                    (d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) / ab, -1.,
                    1.);
                const auto& p = coeffs_[type];
                energy_total +=
                    p.scale
                    * (p.c0 + p.c1 * cosine + p.c2 * (2 * cosine * cosine - 1));
                if constexpr (Force || Virial) {
                    // Differentiate in cos(theta), including at collinearity.
                    const double a = p.scale * (p.c1 + 4 * p.c2 * cosine);
                    double fi[3], fk[3];
                    const double a11 = a * cosine / aa, a22 = a * cosine / bb,
                                 a12 = -a / ab;
                    for (int l = 0; l < 3; ++l) {
                        fi[l] = a11 * d1[l] + a12 * d2[l];
                        fk[l] = a22 * d2[l] + a12 * d1[l];
                    }
                    if constexpr (Force) {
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
                    if constexpr (Virial) {
                        vir_local.add_pair(d1[0], d1[1], d1[2], fi[0], fi[1],
                                           fi[2]);
                        vir_local.add_pair(d2[0], d2[1], d2[2], fk[0], fk[1],
                                           fk[2]);
                    }
                }
            }
            forces.store(c, energy_total, vir_local);
        });
    };
    if (do_force && do_virial)
        evaluate.operator()<true, true>();
    else if (do_force)
        evaluate.operator()<true, false>();
    else if (do_virial)
        evaluate.operator()<false, true>();
    else
        evaluate.operator()<false, false>();
    if (invalid.load(std::memory_order_relaxed))
        throw std::runtime_error(
            "AngleFourier: zero-length minimum-image angle leg");
    const double energy_total = forces.energy();

    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyAngle) += energy_total;
    if (do_virial)
        forces.virial().flush_to(f.meta.get(kStress));

    drops_.evaluated += static_cast<std::uint64_t>(n_tuples);
}

void AngleFourier::destroy(const DestroyContext& /*ctx*/) {
    drops_.report("AngleFourier");
    drops_.reset();
    cache_.clear();
}

} // namespace cpu
} // namespace ATV
