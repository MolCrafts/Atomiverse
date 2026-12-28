/// @brief Ordered umbrella improper (LAMMPS 22 Jul 2025, ImproperUmbrella).
#include "atomiverse/cpu/potentials/improper_umbrella.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include <algorithm>
#include <atomic>
#include <numbers>
#include <stdexcept>

#include <cstddef>
#include <cstdint>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV {
namespace cpu {

ImproperUmbrella::ImproperUmbrella(std::vector<double> K,
                                   std::vector<double> w0) {
    if (K.empty() || K.size() != w0.size())
        throw std::invalid_argument(
            "ImproperUmbrella requires matching nonempty K and w0");
    for (size_t i = 0; i < K.size(); ++i) {
        const double w = w0[i];
        if (!std::isfinite(K[i]) || !std::isfinite(w))
            throw std::invalid_argument(
                "ImproperUmbrella requires finite K and w0");
        double scale = K[i];
        if (w != 0) {
            const double sine = std::sin(w);
            if (std::remainder(w, std::numbers::pi) == 0 || sine * sine == 0)
                throw std::invalid_argument("ImproperUmbrella: singular w0");
            scale /= sine * sine;
            if (!std::isfinite(scale))
                throw std::invalid_argument(
                    "ImproperUmbrella: coefficient overflow");
        }
        coeff_.push_back({scale, std::cos(w), w == 0});
    }
}

void ImproperUmbrella::build(const BuildContext& ctx) {
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(n_threads, ctx.frame.capacity());
}

void ImproperUmbrella::compute(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    const auto num_improper = f.span(kAtom_num_improper);
    const auto improper_atom = f.span(kAtom_improper_atom);
    const auto improper_type = f.span(kAtom_improper_type);

    const md::ResolveView rv(ctx);
    const int nlocal = rv.n_local();

    // Same layout as dihedrals: {i1, i2, i3, i4, type}; owner = i2 (central).
    if (cache_.stale(ctx)) {
        cache_.flat.clear();
        cache_.dropped_at_build = 0;
        for (int i2 = 0; i2 < nlocal; ++i2) {
            const int ni = num_improper[i2];
            for (int m = 0; m < ni; ++m) {
                const int type = improper_type(i2, m);
                if (type < 0 || static_cast<std::size_t>(type) >= coeff_.size())
                    throw std::runtime_error(
                        "ImproperUmbrella: topology type "
                        + std::to_string(type) + " has no coefficients ("
                        + std::to_string(coeff_.size()) + " types given)");
                const int i1 = rv.resolve(improper_atom(i2, 3 * m + 0));
                const int i3 = rv.resolve(improper_atom(i2, 3 * m + 1));
                const int i4 = rv.resolve(improper_atom(i2, 3 * m + 2));
                if (i1 < 0 || i3 < 0 || i4 < 0) {
                    ++cache_.dropped_at_build;
                    continue;
                }
                cache_.flat.push_back(i1);
                cache_.flat.push_back(i2);
                cache_.flat.push_back(i3);
                cache_.flat.push_back(i4);
                cache_.flat.push_back(type);
            }
        }
        cache_.mark_built(ctx);
        drops_.dropped += cache_.dropped_at_build;
    }
    cache_.require_complete(ctx, "ImproperUmbrella");
    const int n_tuples = static_cast<int>(cache_.flat.size()) / 5;
    if (n_tuples == 0)
        return;
    const int* __restrict tup = cache_.flat.data();

    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);

    std::atomic<bool> invalid{false};
    md::ForcePass forces(ctx);

    // Each chunk keeps its own energy and virial and stores them once;
    // ForcePass sums the chunks in order (deterministic per thread count).
    forces.for_each_chunk(n_tuples, [&](int c, int t_begin, int t_end,
                                        md::ForceRows tf) {
        double energy_total = 0;
        md::Voigt6 vir_local;

        for (int t = t_begin; t < t_end; ++t) {
            const int i1 = tup[5 * t + 0];
            const int i2 = tup[5 * t + 1];
            const int i3 = tup[5 * t + 2];
            const int i4 = tup[5 * t + 3];
            const int type = tup[5 * t + 4];

            auto arm = [&](int j) {
                double x = x_ptr[j] - x_ptr[i1], y = y_ptr[j] - y_ptr[i1],
                       z = z_ptr[j] - z_ptr[i1];
                f.box.min_image(x, y, z);
                return Vec3{x, y, z};
            };
            const Vec3 u = arm(i2), v = arm(i3), h = arm(i4);
            const Vec3 area = u.cross(v);
            constexpr double floor = 0.001;
            const double ir = 1 / std::max(area.norm(), floor),
                         ih = 1 / std::max(h.norm(), floor);
            const Vec3 n = area * ir, q = h * ih;
            const double raw = n.dot(q);
            if (!(std::abs(raw) <= 1.05)) {
                invalid = true;
                continue;
            }
            const double cosine = std::clamp(raw, -1., 1.);
            double s = std::max(std::sqrt(1 - cosine * cosine), floor);
            // Opposing projections require both lengths, even near cancellation.
            const double hu = h.dot(u), hv = h.dot(v);
            if ((hu > 0 && hv > 0)
                || (!(hu < 0 && hv < 0) && hu / u.norm() + hv / v.norm() > 0))
                s = -s;
            const auto& a = coeff_[type];
            const double d = s - a.cosine;
            const double derivative = a.planar ? -a.scale : a.scale * d;
            energy_total += a.planar ? a.scale * (1 - s) : 0.5 * derivative * d;
            if (!ctx.forces_requested && !ctx.stress_requested)
                continue;
            const double b = derivative * cosine / s;
            const Vec3 p = q - n * cosine;
            const Vec3 fj = v.cross(p) * (ir * b), fk = p.cross(u) * (ir * b),
                       fl = (n - q * cosine) * (ih * b);
            const Vec3 fi = (fj + fk + fl) * (-1);
            if (ctx.forces_requested) {
                auto scatter = [&](int j, const Vec3& force) {
                    tf.fx[j] += force.x();
                    tf.fy[j] += force.y();
                    tf.fz[j] += force.z();
                };
                scatter(i1, fi);
                scatter(i2, fj);
                scatter(i3, fk);
                scatter(i4, fl);
            }
            if (ctx.stress_requested) {
                auto tally = [&](const Vec3& r, const Vec3& force) {
                    vir_local.add_pair(r.x(), r.y(), r.z(), force.x(),
                                       force.y(), force.z());
                };
                tally(u * (-1), fi);
                tally(v - u, fk);
                tally(h - u, fl);
            }
        }
        forces.store(c, energy_total, vir_local);
    });
    if (invalid)
        throw std::runtime_error("ImproperUmbrella: invalid plane projection");
    const double energy_total = forces.energy();
    const md::Voigt6 vir = forces.virial();

    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyImproper) += energy_total;
    if (ctx.stress_requested)
        vir.flush_to(f.meta.get(kStress));

    drops_.evaluated += static_cast<std::uint64_t>(n_tuples);
}

void ImproperUmbrella::destroy(const DestroyContext& /*ctx*/) {
    drops_.report("ImproperUmbrella");
    drops_.reset();
    cache_.clear();
}

} // namespace cpu
} // namespace ATV
