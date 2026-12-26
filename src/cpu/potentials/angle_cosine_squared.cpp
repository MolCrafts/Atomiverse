/// @file cpu/potentials/angle_cosine_squared.cpp
/// @brief LAMMPS cosine/squared angle potential.
/// Port of src/MOLECULE/angle_cosine_squared.cpp (coeff and compute) and
/// src/angle.cpp (ev_tally), c7ae612a9497437412cb787b78769570f48653dd.
/// Copyright (2003) Sandia Corporation. GNU General Public License.
#include "atomiverse/cpu/potentials/angle_cosine_squared.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include <algorithm>
#include <atomic>
#include <utility>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV {
namespace cpu {

AngleCosineSquared::AngleCosineSquared(std::vector<double> K,
                                       std::vector<double> theta0)
    : K_(std::move(K)), cos0_(std::move(theta0)) {
    if (K_.empty() || K_.size() != cos0_.size())
        throw std::invalid_argument(
            "AngleCosineSquared: K and theta0 must have equal nonzero length");
    for (size_t i = 0; i < K_.size(); ++i) {
        if (!std::isfinite(K_[i]) || !std::isfinite(cos0_[i]))
            throw std::invalid_argument(
                "AngleCosineSquared: coefficients must be finite");
        cos0_[i] = std::cos(cos0_[i]);
    }
}

void AngleCosineSquared::build(const BuildContext& ctx) {
    const auto counts = ctx.frame.span(kAtom_num_angle);
    size_t count = 0;
    for (int j = 0; j < ctx.frame.nlocal(); ++j)
        count += counts[j];
    cache_.flat.reserve(4 * count);
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(n_threads, ctx.frame.capacity());
}

void AngleCosineSquared::compute(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    const auto num_angle = f.span(kAtom_num_angle);
    const auto angle_atom = f.span(kAtom_angle_atom);
    const auto angle_type = f.span(kAtom_angle_type);

    const md::ResolveView rv(ctx);
    const int nlocal = rv.n_local();

    // Layout {i, j, k, type} per angle, j = centre/owner (LAMMPS anglelist
    // order i1, i2, i3).
    if (cache_.stale(ctx)) {
        cache_.flat.clear();
        cache_.rows = 0;
        cache_.dropped_at_build = 0;
        for (int j = 0; j < nlocal; ++j) {
            const int na = num_angle[j];
            for (int m = 0; m < na; ++m) {
                const int i = rv.resolve(angle_atom(j, 2 * m + 0));
                const int k = rv.resolve(angle_atom(j, 2 * m + 1));
                if (i < 0 || k < 0) {
                    ++cache_.dropped_at_build;
                    continue;
                }
                const int type = angle_type(j, m);
                if (type < 0 || static_cast<size_t>(type) >= K_.size())
                    throw std::runtime_error("AngleCosineSquared: angle type "
                                             + std::to_string(type)
                                             + " outside the K table");
                cache_.rows = std::max({cache_.rows, i + 1, j + 1, k + 1});
                cache_.flat.push_back(i);
                cache_.flat.push_back(j);
                cache_.flat.push_back(k);
                cache_.flat.push_back(type);
            }
        }
        cache_.mark_built(ctx);
        drops_.dropped += cache_.dropped_at_build;
    }
    cache_.require_complete(ctx, "AngleCosineSquared");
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
    std::atomic<bool> invalid{false};
    forces.for_each_chunk(
        n_tuples, cache_.rows, md::ForcePass::kMinTermsPerThread,
        [&](int begin, int end) {
            int lo = cache_.rows, hi = 0;
            for (int t = begin; t < end; ++t) {
                const int* a = tup + 4 * t;
                lo = std::min({lo, a[0], a[1], a[2]});
                hi = std::max({hi, a[0], a[1], a[2]});
            }
            return std::pair{lo, hi + 1};
        },
        [&](int c, int t_begin, int t_end, md::ForceRows tf) {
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

                const double p = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2];
                const double q = d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2];
                if (p == 0 || q == 0) {
                    invalid.store(true, std::memory_order_relaxed);
                    continue;
                }
                const double r = std::sqrt(p) * std::sqrt(q);
                const double cosine = std::clamp(
                    (d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) / r, -1.,
                    1.);
                const double delta = cosine - cos0_[type];
                const double kd = K_[type] * delta;
                energy_total += kd * delta;
                if (!do_force && !do_virial)
                    continue;

                // dU/dcos(theta) stays finite at either collinear limit.
                const double a = 2 * kd;
                const double a11 = a * cosine / p, a12 = -a / r,
                             a22 = a * cosine / q;
                double f1[3], f3[3];
                for (int d = 0; d < 3; ++d) {
                    f1[d] = a11 * d1[d] + a12 * d2[d];
                    f3[d] = a22 * d2[d] + a12 * d1[d];
                }
                if (do_force) {
                    tf.fx[i] += f1[0];
                    tf.fy[i] += f1[1];
                    tf.fz[i] += f1[2];
                    tf.fx[k] += f3[0];
                    tf.fy[k] += f3[1];
                    tf.fz[k] += f3[2];
                    tf.fx[j] -= f1[0] + f3[0];
                    tf.fy[j] -= f1[1] + f3[1];
                    tf.fz[j] -= f1[2] + f3[2];
                }
                if (do_virial) {
                    vir_local.add_pair(d1[0], d1[1], d1[2], f1[0], f1[1],
                                       f1[2]);
                    vir_local.add_pair(d2[0], d2[1], d2[2], f3[0], f3[1],
                                       f3[2]);
                }
            }
            forces.store(c, energy_total, vir_local);
        });
    if (invalid.load(std::memory_order_relaxed))
        throw std::runtime_error("AngleCosineSquared: zero-length angle arm");
    const double energy_total = forces.energy();
    const md::Voigt6 vir = forces.virial();

    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyAngle) += energy_total;
    if (do_virial)
        vir.flush_to(f.meta.get(kStress));

    drops_.evaluated += static_cast<std::uint64_t>(n_tuples);
}

void AngleCosineSquared::destroy(const DestroyContext& /*ctx*/) {
    drops_.report("AngleCosineSquared");
    drops_.reset();
    cache_.clear();
}

} // namespace cpu
} // namespace ATV
