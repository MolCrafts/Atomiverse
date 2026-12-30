/// @file cpu/potentials/periodic_torsion.cpp
/// @brief Shared periodic torsion loop (charmm / fourier / helix / cvff).

#include "atomiverse/cpu/potentials/periodic_torsion.h"
#include "atomiverse/core/internal/cvff_force.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/resolve_view.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::cpu::md
{

namespace
{
// Guo & Thirumalai, J. Mol. Biol. 263, 323 (1996). The first
// normal uses forward bonds, so its dot with b3 signs sin φ.
double helix(const dihedral_geom::Geometry& g, const double* k, double cosine, double raw, double& derivative)
{
    if (std::abs(raw) > 1.05)
        ATV_WARN_CAT("md", "DihedralHelix: projected cosine {} outside [-1,1]", raw);
    const bool negative = g.n1x * g.b3x + g.n1y * g.b3y + g.n1z * g.b3z < 0;
    const double square = cosine * cosine;
    const double sine = (negative ? -1 : 1) * std::sqrt(1 - square);
    // Near planarity tiny transverse components subtract two large
    // forces. Evaluate the phases directly to avoid cancellation
    // when 1-c² loses more than four decimal digits. Only the
    // denominator gets the positive floor.
    if (std::abs(sine) < 1e-2)
    {
        const double phi = (negative ? -1 : 1) * std::acos(cosine);
        const double shifted = phi + std::numbers::pi / 4;
        const double s = std::sin(phi);
        const double inverse = 1 / (std::abs(s) < 1e-5 ? 1e-5 : s);
        // Scale each torque before summing to preserve the small shear virial.
        derivative = -k[0] + 3 * k[1] * std::sin(3 * phi) * inverse + k[2] * std::sin(shifted) * inverse;
        return k[0] * (1 - cosine) + k[1] * (1 + std::cos(3 * phi)) + k[2] * (1 + std::cos(shifted));
    }
    // Triple angle and π/4 addition give E and dE/dcos φ in one pass.
    const double h = k[2] / std::numbers::sqrt2;
    derivative = -k[0] + (3 * k[1] * sine * (4 * square - 1) + h * (sine + cosine)) / sine;
    return k[0] * (1 - cosine) + k[1] * (1 + cosine * (4 * square - 3)) + k[2] + h * (cosine - sine);
}
} // namespace

PeriodicTorsionSet::PeriodicTorsionSet(const std::vector<std::vector<TorsionTerm>>& terms, Topology topology,
                                       const char* style)
    : table_(terms, style), topology_(topology), style_(style)
{
}

void PeriodicTorsionSet::build(const BuildContext& ctx)
{
    const std::size_t width = ctx.frame.meta.get(topology_ == Topology::Improper ? kImproperPerAtom : kDihedralPerAtom);
    const std::size_t capacity = ctx.frame.capacity();
    if (capacity && width > std::numeric_limits<int>::max() / 5 / capacity)
        throw std::length_error(std::string(style_) + ": too many tuples");
    cache_.flat.reserve(5 * capacity * width);
    if (ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

std::string_view PeriodicTorsionSet::rebuild_tuples_(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const bool improper = topology_ == Topology::Improper;
    std::string_view issue;
    const auto width = f.meta.get(improper ? kImproperPerAtom : kDihedralPerAtom);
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
        if (count[i2] < 0 || count[i2] > width ||
            static_cast<std::size_t>(count[i2]) > (cache_.flat.capacity() - cache_.flat.size()) / 5)
        {
            issue = "invalid tuple count or topology exceeds setup capacity";
            continue;
        }
        for (int m = 0; m < count[i2]; ++m)
        {
            const auto key = cache_.coefficient(type(i2, m));
            if (!key)
                continue;
            const int t = *key;
            if (t < 0 || t >= ntypes)
            {
                issue = "supply coefficients for every zero-based topology type";
                continue;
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
    return issue;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one hot loop over the torsions
void PeriodicTorsionSet::compute(const LaunchContext& ctx)
{
    const bool rebuild = cache_.stale(ctx);
    cache_.require_complete(ctx, style_, rebuild ? rebuild_tuples_(ctx) : std::string_view{});
    if (rebuild)
        cache_.mark_built(ctx);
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
    auto walk = [&]<bool Weighted, bool Helix = false> {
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
                bool angle = false;
                if constexpr (Helix)
                {
                    // Image the sites about the tuple owner before subtracting nearby coordinates.
                    // Rounding a box-length difference first perturbs the near-planar 1/sin φ torque.
                    auto image = [&](int i, const Vec3& origin) {
                        const Vec3 site{x[i], y[i], z[i]};
                        const Vec3 delta = site - origin;
                        Vec3 bond = delta;
                        min_image(bond.x(), bond.y(), bond.z());
                        return site + (bond - delta);
                    };
                    const Vec3 r2{x[i2], y[i2], z[i2]};
                    const Vec3 r1 = image(i1, r2);
                    const Vec3 r3 = image(i3, r2);
                    const Vec3 r4 = image(i4, r3);
                    angle = dihedral_geom::fill(
                        r1.x(), r1.y(), r1.z(), r2.x(), r2.y(), r2.z(), r3.x(), r3.y(), r3.z(), r4.x(), r4.y(), r4.z(),
                        [](double&, double&, double&) {}, g);
                }
                else
                {
                    angle = dihedral_geom::fill(x[i1], y[i1], z[i1], x[i2], y[i2], z[i2], x[i3], y[i3], z[i3], x[i4],
                                                y[i4], z[i4], min_image, g);
                }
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
                if constexpr (Helix)
                {
                    const double* k = table.K + table.offset[t];
                    auto evaluate = [&](double cosine, double raw, double& derivative) {
                        return helix(g, k, cosine, raw, derivative);
                    };
                    energy_total += ATV::internal::cosine_force(g, evaluate, f1x, f1y, f1z, f2x, f2y, f2z, f3x, f3y,
                                                                f3z, f4x, f4y, f4z);
                }
                else if (topology_ == Topology::Improper)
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
    if (projection_ == Projection::Helix)
    {
        walk.template operator()<false, true>();
    }
    else if (endpoint_.weight.empty())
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
