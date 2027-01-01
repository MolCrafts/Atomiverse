#include "dftb3_3ob_sampling.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_density.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::semiempirical::internal
{
// A driver may reorder atoms between force calls. Rebind AO ranges to
// the current rows while retaining storage for the same basis size.
int Dftb3Density::bind_atoms(Frame& f, int charge)
{
    if (f.nlocal() != n)
        throw std::invalid_argument("DFTB3: rebuild after changing atom count");
    const auto z = f.span(kAtom_atomic_number);
    std::int64_t electrons = -static_cast<std::int64_t>(charge);
    for (int a = 0; a < n; ++a)
    {
        el[a] = &element_3ob(z[a]);
        offset[a + 1] = offset[a] + el[a]->n_ao;
        electrons += static_cast<int>(el[a]->n_val);
        u[a] = el[a]->hubbard_u;
        species[a] = z[a];
    }
    if (electrons <= 0 || electrons > 2 * static_cast<std::int64_t>(offset.back()))
        throw std::invalid_argument("DFTB3: charge must leave a positive electron count within the basis capacity");
    if (electrons % 2)
        throw std::invalid_argument("DFTB3: closed shell requires even electron count");

    return static_cast<int>(electrons / 2);
}

Dftb3Density::Dftb3Density(Frame& f, const DFTB3& method, bool need_forces)
    : n(f.nlocal()), species(n), offset(n + 1), el(n), u(n), du(n), x(n), y(n), bz(n),
      dist(method.boundary() == DftbBoundary::cluster ? static_cast<size_t>(n) * n : 0), v(n), kernel(n),
      occ(bind_atoms(f, method.charge())), orbital_count(occ)
{
    if (method.boundary() == DftbBoundary::lattice)
        lattice = std::make_unique<Dftb3Lattice>(n);
    m = offset.back();

    // Convert just the 3ob inputs and outputs. A converted Frame
    // would allocate and copy unrelated columns on every driver step.
    if (units::needs_conversion(f, "electronic"))
    {
        const auto native = units::PhysicalUnits::from_style("electronic");
        const auto run = units::PhysicalUnits::from_style(units::frame_profile(f), units::reduced_reference(f));
        to_angstrom = units::convert(1., run.length(), native.length());
        from_ev = units::convert(1., native.energy(), run.energy());
        from_force = units::convert(1., native.force(), run.force());
        from_charge = units::convert(1., native.charge(), run.charge());
    }
    if (!lattice)
    {
        // The Coulomb tail needs every molecular partner, even beyond the SK cutoff.
        // Keep only the complete row topology. It survives reordering and motion
        // because every launch recomputes displacements in open space.
        Frame positions(n);
        double diameter2 = 0.;
        for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const auto source = f.span(key);
            auto column = positions.span(key);
            double lo = 0.;
            double hi = 0.;
            for (int a = 0; a < n; ++a)
            {
                const double value = (source[a] - source[0]) * to_angstrom;
                if (!std::isfinite(value))
                    throw std::invalid_argument("DFTB3: nonfinite position");
                column[a] = static_cast<StorageReal>(value);
                lo = std::min(lo, value);
                hi = std::max(hi, value);
            }
            diameter2 += (hi - lo) * (hi - lo);
        }
        const double reach = std::sqrt(diameter2) * 1.001 + .01;
        if (!std::isfinite(reach))
            throw std::invalid_argument("DFTB3: nonfinite cluster diameter");
        NeighborList<> neighbor(reach, 0.);
        FramePairs snapshot(positions, neighbor);
        kernel.bind_cluster(NearestPairs(snapshot.context(), NeighborListMode::Full, reach, "DFTB3").list());
    }
    if (method.as_neighbor_consumer())
    {
        const Box box(f.box.cell() * (to_angstrom * units::kAngstromInBohr), f.box.periodic());
        if (!(box.volume() > 0.) || !std::isfinite(box.volume()) ||
            box.periodic() != std::array<bool, 3>{true, true, true})
            throw std::invalid_argument("DFTB3: lattice requires a fully periodic 3D cell");
        const double reach = DftbImages::bond_cutoff() * units::kAngstromInBohr;
        lattice->prepare_cell(box, reach);
        // Diagonal SCC also needs image rows at Gamma, where stress uses real orbitals.
        const auto points = cpu::electronic::sample_kpoints(method.k_points());
        if (beyond_gamma(points))
            mesh.emplace(m, occ, points, box, reach);
    }
    if (!mesh)
    {
        eigen = std::make_unique<FactoredOrbitals>(m);
        eps.resize({static_cast<std::size_t>(m)});
    }
    if (need_forces)
    {
        force = std::make_unique<ForceScratch3ob>(mesh ? 0 : m, mesh ? 0 : occ);
        for (auto& axis : forces)
            axis.resize(n);
    }
    diag.resize(m);
    ao_shift.resize(m);
    const auto count = static_cast<std::size_t>(m);
    for (auto* matrix : {&h0, &s})
        matrix->resize({count, count});
    if (!mesh)
    {
        for (auto* matrix : {&h, &p})
            matrix->resize({count, count});
    }
}
} // namespace ATV::cpu::semiempirical::internal
