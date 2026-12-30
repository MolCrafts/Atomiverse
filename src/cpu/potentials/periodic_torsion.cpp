/// @file cpu/potentials/periodic_torsion.cpp
/// @brief Shared periodic torsion loop (charmm / fourier / cvff).

#include "atomiverse/cpu/potentials/periodic_torsion.h"
#include "atomiverse/core/internal/cvff_force.h"
#include "atomiverse/cpu/potentials/resolve_view.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV::cpu::md
{

PeriodicTorsionSet::PeriodicTorsionSet(const std::vector<std::vector<TorsionTerm>>& terms, Topology topology,
                                       const char* style)
    : table_(terms, style), topology_(topology), style_(style)
{
}

void PeriodicTorsionSet::build(const BuildContext& ctx)
{
    cache_.flat.reserve(5ULL * ctx.frame.capacity() *
                        ctx.frame.meta.get(topology_ == Topology::Improper ? kImproperPerAtom : kDihedralPerAtom));
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    if (ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(n_threads, ctx.frame.capacity());
}

void PeriodicTorsionSet::rebuild_tuples_(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const bool improper = topology_ == Topology::Improper;
    const auto count = f.span(improper ? kAtom_num_improper : kAtom_num_dihedral);
    const auto atom = f.span(improper ? kAtom_improper_atom : kAtom_dihedral_atom);
    const auto type = f.span(improper ? kAtom_improper_type : kAtom_dihedral_type);
    const ResolveView rv(ctx);
    const int nlocal = rv.n_local();
    const int ntypes = table_.n_types();

    cache_.invalidate();
    cache_.flat.clear();
    cache_.dropped_at_build = 0;
    // Layout {i1, i2, i3, i4, type}; owner = i2 for both topologies.
    for (int i2 = 0; i2 < nlocal; ++i2)
    {
        for (int m = 0; m < count[i2]; ++m)
        {
            const auto key = cache_.coefficient(type(i2, m));
            if (!key)
                continue;
            const int t = *key;
            if (t < 0 || t >= ntypes)
            {
                throw std::runtime_error(std::string(style_) + ": topology type " + std::to_string(t) +
                                         " has no coefficients (" + std::to_string(ntypes) + " types given)");
            }
            const int i1 = rv.resolve(atom(i2, 3 * m + 0));
            const int i3 = rv.resolve(atom(i2, 3 * m + 1));
            const int i4 = rv.resolve(atom(i2, 3 * m + 2));
            if (i1 < 0 || i3 < 0 || i4 < 0)
            {
                ++cache_.dropped_at_build;
                continue;
            }
            if (!table_.active[static_cast<std::size_t>(t)] &&
                (endpoint_.weight.empty() || (endpoint_.weight[t] == 0.0)))
                continue; // all-zero type: exactly no energy or force
            cache_.flat.insert(cache_.flat.end(), {i1, i2, i3, i4, t});
        }
    }
    cache_.mark_built(ctx);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one hot loop over the torsions
void PeriodicTorsionSet::compute(const LaunchContext& ctx)
{
    if (cache_.stale(ctx))
        rebuild_tuples_(ctx);
    cache_.require_complete(ctx, style_);
    const int n_tuples = static_cast<int>(cache_.flat.size()) / 5;
    if (n_tuples == 0)
        return;

    auto& f = ctx.frame;
    const int* __restrict tup = cache_.flat.data();
    const StorageReal* __restrict x = f.span(kAtom_x);
    const StorageReal* __restrict y = f.span(kAtom_y);
    const StorageReal* __restrict z = f.span(kAtom_z);

    const Box& box = f.box;
    auto min_image = [&box](double& ax, double& ay, double& az) { box.min_image(ax, ay, az); };
    const bool do_virial = compute_stress_ && ctx.stress_requested;
    const bool do_forces = ctx.forces_requested;

    const ATV::internal::PeriodicView table{table_.offset.data(),    table_.K.data(),         table_.n.data(),
                                            table_.cos_delta.data(), table_.sin_delta.data(), table_.active.data()};

    // Each chunk keeps its own energy and virial and stores them once;
    // ForcePass sums the chunks in order (deterministic per thread count).
    auto walk = [&]<bool Weighted> {
        const StorageReal* charge = nullptr;
        const int* types = nullptr;
        if constexpr (Weighted)
        {
            charge = std::as_const(f).span(kAtom_charge).data();
            types = f.span(kAtom_type).data();
        }
        ForcePass forces(ctx);
        forces.for_each_chunk(n_tuples, [&](int c, int q_begin, int q_end, ForceRows tf) {
            double energy_total = 0.0;
            double pair = 0;
            Voigt6 vir_local;

            for (int q = q_begin; q < q_end; ++q)
            {
                const int i1 = tup[5 * q + 0];
                const int i2 = tup[5 * q + 1];
                const int i3 = tup[5 * q + 2];
                const int i4 = tup[5 * q + 3];
                const int t = tup[5 * q + 4];

                dihedral_geom::Geometry g;
                const bool angle = dihedral_geom::fill(x[i1], y[i1], z[i1], x[i2], y[i2], z[i2], x[i3], y[i3], z[i3],
                                                       x[i4], y[i4], z[i4], min_image, g);
                if constexpr (Weighted)
                {
                    if (const double w = endpoint_.weight[t]; w != 0)
                    {
                        const auto e = ATV::internal::charmm_endpoint(
                            g, endpoint_.pairs[types[i1] * endpoint_.stride + types[i4]], w,
                            ctx.runtime.units.coulomb_constant() * charge[i1] * charge[i4]);
                        pair += e.energy;
                        if (do_forces)
                        {
                            tf.fx[i1] += e.fx;
                            tf.fy[i1] += e.fy;
                            tf.fz[i1] += e.fz;
                            tf.fx[i4] -= e.fx;
                            tf.fy[i4] -= e.fy;
                            tf.fz[i4] -= e.fz;
                        }
                        if (do_virial)
                            vir_local.add_pair(e.dx, e.dy, e.dz, e.fx, e.fy, e.fz);
                    }
                }
                if (!angle)
                    continue;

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
                if (topology_ == Topology::Improper)
                {
                    energy_total += ATV::internal::torsion_force(ATV::internal::CvffView{table}, t, g, f1x, f1y, f1z,
                                                                 f2x, f2y, f2z, f3x, f3y, f3z, f4x, f4y, f4z);
                }
                else
                {
                    energy_total += ATV::internal::torsion_force(table, t, g, f1x, f1y, f1z, f2x, f2y, f2z, f3x, f3y,
                                                                 f3z, f4x, f4y, f4z);
                }
                if (do_forces)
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
                if (do_virial)
                {
                    vir_local.add_pair(-g.b1x, -g.b1y, -g.b1z, f1x, f1y, f1z);
                    vir_local.add_pair(g.b2x, g.b2y, g.b2z, f3x + f4x, f3y + f4y, f3z + f4z);
                    vir_local.add_pair(g.b3x, g.b3y, g.b3z, f4x, f4y, f4z);
                }
            }
            forces.store(c, energy_total, vir_local, pair);
        });
        const double energy_total = forces.energy();
        const Voigt6 vir = forces.virial();

        f.meta.get(kEnergy) += energy_total;
        if constexpr (Weighted)
        {
            f.meta.get(kEnergyPair) += forces.extra();
            f.meta.get(kEnergy) += forces.extra();
        }
        f.meta.get(topology_ == Topology::Improper ? kEnergyImproper : kEnergyDihedral) += energy_total;
        if (do_virial)
            vir.flush_to(f.meta.get(kStress));
    };
    if (endpoint_.weight.empty())
    {
        walk.template operator()<false>();
    }
    else
    {
        walk.template operator()<true>();
    }
}

void PeriodicTorsionSet::destroy() { cache_.clear(); }

} // namespace ATV::cpu::md
