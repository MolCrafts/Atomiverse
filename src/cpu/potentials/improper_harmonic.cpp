/// @file cpu/potentials/improper_harmonic.cpp
/// @brief CPU ImproperHarmonic — V = K(χ − χ₀)².

#include "atomiverse/cpu/potentials/improper_harmonic.h"
#include "atomiverse/core/internal/improper_harmonic.h"
#include "atomiverse/cpu/potentials/resolve_view.h"

#include <cstddef>
#include <cstdint>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV::cpu
{

ImproperHarmonic::ImproperHarmonic(std::vector<double> K, std::vector<double> chi0)
    : K_(std::move(K)), chi0_(std::move(chi0))
{
    ATV::internal::validate_improper_harmonic(K_, chi0_);
}

void ImproperHarmonic::build(const BuildContext& ctx)
{
    cache_.flat.reserve(5ULL * ctx.frame.capacity() * ctx.frame.meta.get(kImproperPerAtom));
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(n_threads, ctx.frame.capacity());
}

void ImproperHarmonic::compute(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const auto num_improper = f.span(kAtom_num_improper);
    const auto improper_atom = f.span(kAtom_improper_atom);
    const auto improper_type = f.span(kAtom_improper_type);

    const md::ResolveView rv(ctx);
    const int nlocal = rv.n_local();

    // Same layout as dihedrals: {i1, i2, i3, i4, type}; owner = i2 (central).
    if (cache_.stale(ctx))
    {
        cache_.invalidate();
        cache_.flat.clear();
        cache_.dropped_at_build = 0;
        for (int i2 = 0; i2 < nlocal; ++i2)
        {
            const int ni = num_improper[i2];
            for (int m = 0; m < ni; ++m)
            {
                const auto key = cache_.coefficient(improper_type(i2, m));
                if (!key)
                    continue;
                const int type = *key;
                if (type < 0 || static_cast<std::size_t>(type) >= K_.size())
                {
                    throw std::runtime_error("ImproperHarmonic: topology type " + std::to_string(type) +
                                             " has no coefficients (" + std::to_string(K_.size()) + " types given)");
                }
                const int i1 = rv.resolve(improper_atom(i2, 3 * m + 0));
                const int i3 = rv.resolve(improper_atom(i2, 3 * m + 1));
                const int i4 = rv.resolve(improper_atom(i2, 3 * m + 2));
                if (i1 < 0 || i3 < 0 || i4 < 0)
                {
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
    }
    cache_.require_complete(ctx, "ImproperHarmonic");
    const int n_tuples = static_cast<int>(cache_.flat.size()) / 5;
    if (n_tuples == 0)
        return;
    const int* __restrict tup = cache_.flat.data();

    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);

    const ATV::internal::HarmonicImproperView table{K_.data(), chi0_.data()};
    md::ForcePass forces(ctx);

    // Each chunk keeps its own energy and virial and stores them once;
    // ForcePass sums the chunks in order (deterministic per thread count).
    forces.for_each_chunk(n_tuples, [&](int c, int t_begin, int t_end, md::ForceRows tf) {
        double energy_total = 0;
        md::Voigt6 vir_local;

        for (int t = t_begin; t < t_end; ++t)
        {
            const int i1 = tup[5 * t + 0];
            const int i2 = tup[5 * t + 1];
            const int i3 = tup[5 * t + 2];
            const int i4 = tup[5 * t + 3];
            const int type = tup[5 * t + 4];

            dihedral_geom::Geometry g;
            const bool ok = dihedral_geom::fill(
                x_ptr[i1], y_ptr[i1], z_ptr[i1], x_ptr[i2], y_ptr[i2], z_ptr[i2], x_ptr[i3], y_ptr[i3], z_ptr[i3],
                x_ptr[i4], y_ptr[i4], z_ptr[i4],
                [&](double& ax, double& ay, double& az) { f.box.min_image(ax, ay, az); }, g);
            if (!ok)
                continue;

            double energy = 0;
            double dE_dchi = 0;
            table.evaluate(type, g, energy, dE_dchi);
            energy_total += energy;

            double f1x = 0;
            double f1y = 0;
            double f1z = 0;
            double f2x = 0;
            double f2y = 0;
            double f2z = 0;
            double f3x = 0;
            double f3y = 0;
            double f3z = 0;
            double f4x = 0;
            double f4y = 0;
            double f4z = 0;
            dihedral_geom::forces_from_dE_dphi(g, dE_dchi, f1x, f1y, f1z, f2x, f2y, f2z, f3x, f3y, f3z, f4x, f4y, f4z);

            if (ctx.forces_requested)
            {
                tf.fx[i1] += f1x;
                tf.fy[i1] += f1y;
                tf.fz[i1] += f1z;
                tf.fx[i2] += f2x;
                tf.fy[i2] += f2y;
                tf.fz[i2] += f2z;
                tf.fx[i3] += f3x;
                tf.fy[i3] += f3y;
                tf.fz[i3] += f3z;
                tf.fx[i4] += f4x;
                tf.fy[i4] += f4y;
                tf.fz[i4] += f4z;
            }

            vir_local.add_pair(-g.b1x, -g.b1y, -g.b1z, f1x, f1y, f1z);
            vir_local.add_pair(g.b2x, g.b2y, g.b2z, f3x + f4x, f3y + f4y, f3z + f4z);
            vir_local.add_pair(g.b3x, g.b3y, g.b3z, f4x, f4y, f4z);
        }
        forces.store(c, energy_total, vir_local);
    });
    const double energy_total = forces.energy();
    const md::Voigt6 vir = forces.virial();

    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyImproper) += energy_total;
    if (ctx.stress_requested)
        vir.flush_to(f.meta.get(kStress));
}

void ImproperHarmonic::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }

} // namespace ATV::cpu
