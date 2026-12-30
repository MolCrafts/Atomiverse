#pragma once

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

namespace ATV::cpu::internal
{
// Only the source of the equilibrium length differs between per-type
// stretches and per-bond restraints. Keep the force and virial law together.
template <class Length>
void harmonic_stretch(const LaunchContext& ctx, const md::BondedTuples& tuples, int rows,
                      const std::vector<double>& stiffness, Length length)
{
    auto& f = ctx.frame;
    const int n_tuples = static_cast<int>(tuples.flat.size() / 3);
    if (n_tuples == 0)
        return;
    const int* __restrict tup = tuples.flat.data();

    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);

    // Open this launch's chunks of the Runtime's accumulators once, before
    // the parallel region (see md::ForcePass).
    md::ForcePass forces(ctx);
    const bool do_virial = ctx.stress_requested;

    // Every nonzero lattice translation spans at least one face height.
    // Stay below half the shortest height to leave room for roundoff.
    const double interior = 0.49 * std::min({f.box.face_height(0), f.box.face_height(1), f.box.face_height(2)});

    // Stiff bonds contribute significantly to the stress tensor. Each chunk
    // keeps its own energy and virial and stores them once; ForcePass sums
    // the chunks in order (deterministic for a given thread count).
    forces.for_each_chunk(
        n_tuples, rows, md::ForcePass::kMinTermsPerThread,
        [&](int begin, int end) {
            // Owners are ordered by row. Partners can be anywhere, including
            // across a chunk boundary or in the ghost shell.
            if (begin == end || !ctx.forces_requested)
                return std::pair{0, 0};
            int lo = tup[3 * std::ptrdiff_t{begin}];
            int hi = tup[3 * (std::ptrdiff_t{end} - 1)];
            for (std::ptrdiff_t t = begin; t < end; ++t)
            {
                lo = std::min(lo, tup[3 * t + 1]);
                hi = std::max(hi, tup[3 * t + 1]);
            }
            return std::pair{lo, hi + 1};
        },
        [&](int c, int t_begin, int t_end, md::ForceRows tf) {
            double energy_total = 0;
            md::Voigt6 vir_local;

            // Hot loop over pre-resolved tuples (Newton-bond-ON: each bond is
            // owned by its first endpoint, stored once). Partner `j` may be
            // an owner or a ghost; ghost force halves ship home via CommBrick.
            for (std::ptrdiff_t t = t_begin; t < t_end; ++t)
            {
                const int i = tup[3 * t + 0];
                const int j = tup[3 * t + 1];
                const int type = tup[3 * t + 2];

                double dx = x_ptr[i] - x_ptr[j];
                double dy = y_ptr[i] - y_ptr[j];
                double dz = z_ptr[i] - z_ptr[j];
                double rsq = dx * dx + dy * dy + dz * dz;
                if (!(rsq < interior * interior))
                {
                    f.box.min_image(dx, dy, dz);
                    rsq = dx * dx + dy * dy + dz * dz;
                }
                const double k = stiffness[type];
                double fpair = 0.0;
                const double rest = length(t, type);
                if (rest == 0)
                {
                    // The Cartesian gradient exists even at coincidence.
                    energy_total += k * rsq;
                    fpair = -2 * k;
                }
                else
                {
                    const double r = std::sqrt(rsq);
                    const double dr = r - rest;
                    energy_total += k * dr * dr;
                    // The force is zero when the direction is undefined.
                    fpair = r > 0 ? -2 * k * dr / r : 0;
                }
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

                if (do_virial)
                    vir_local.add_pair(dx, dy, dz, fx_val, fy_val, fz_val);
            }
            forces.store(c, energy_total, vir_local);
        });
    const double energy_total = forces.energy();
    const md::Voigt6 vir = forces.virial();

    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyBond) += energy_total;
    if (ctx.stress_requested)
        vir.flush_to(f.meta.get(kStress));
}
} // namespace ATV::cpu::internal
