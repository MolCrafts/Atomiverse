#include "dftb2_scc.h"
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
double Dftb3Density::bind_atoms(Frame& f, const DFTB3& method)
{
    if (f.nlocal() != n)
        throw std::invalid_argument("DFTB3: rebuild after changing atom count");
    const auto z = f.span(kAtom_atomic_number);
    std::int64_t electrons = -static_cast<std::int64_t>(method.charge());
    for (int a = 0; a < n; ++a)
    {
        el[a] = &element_3ob(z[a], true);
        offset[a + 1] = offset[a] + el[a]->n_ao;
        electrons += static_cast<int>(el[a]->n_val);
        u[a] = el[a]->hubbard_u;
        species[a] = z[a];
    }
    if (electrons <= 0 || electrons > 2 * static_cast<std::int64_t>(offset.back()))
        throw std::invalid_argument("DFTB3: charge must leave a positive electron count within the basis capacity");
    if (unpaired)
    {
        const auto counts = dftb2::resolve_occupancy(static_cast<double>(electrons), unpaired + 1);
        if (counts.n_alpha > offset.back())
            throw std::invalid_argument("DFTB3: multiplicity exceeds orbital capacity");
        return counts.n_alpha;
    }
    if (electrons % 2 && !(method.boundary() == DftbBoundary::lattice && method.electronic_temperature() > 0.))
        throw std::invalid_argument("DFTB3: closed shell requires even electron count");

    return 0.5 * static_cast<double>(electrons);
}

Dftb3Density::Dftb3Density(Frame& f, const DFTB3& method, bool need_forces)
    : unpaired(method.multiplicity() - 1), n(f.nlocal()), species(n), offset(n + 1), el(n), u(n), du(n), x(n), y(n),
      bz(n), dist(method.boundary() == DftbBoundary::cluster ? static_cast<size_t>(n) * n : 0), v(n), kernel(n),
      occupied(bind_atoms(f, method)), occ(static_cast<int>(occupied)), requested_columns(occ)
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
    if (method.dispersion())
        dispersion.emplace(f, *method.dispersion(), to_angstrom);
    if (!lattice && !unpaired)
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
    const double width = method.electronic_temperature() * units::kB_ev_per_k;
    if (lattice && (method.as_neighbor_consumer() || uses_spd_3ob(f)))
    {
        const Box box(f.box.cell() * (to_angstrom * units::kAngstromInBohr), f.box.periodic());
        if (!(box.volume() > 0.) || !std::isfinite(box.volume()) ||
            box.periodic() != std::array<bool, 3>{true, true, true})
            throw std::invalid_argument("DFTB3: lattice requires a fully periodic 3D cell");
        const double reach = spd_cutoff_3ob() * units::kAngstromInBohr;
        lattice->prepare_cell(box, reach);
        // A thermal Gamma point uses the same weighted filling as a mesh.
        // Its Bloch matrices and eigensolver remain real.
        if (method.electronic_temperature() > 0.)
        {
            const auto& quadrature =
                std::visit([&](const auto& sampling) -> Dftb2Filling& { return thermal.emplace(sampling, m, width); },
                           method.k_points());
            mesh.emplace(m, occupied, quadrature.points(), box, reach);
        }
        else
        {
            const auto points = cpu::electronic::sample_kpoints(method.k_points());
            if (beyond_gamma(points))
                mesh.emplace(m, occupied, points, box, reach);
        }
    }
    const Gfn1Filling::HartreeWidth width_ha{width * units::kEvInHartree};
    if (!mesh)
    {
        // In an open shell each spin spectrum holds one electron per level.
        if (unpaired)
        {
            filling.emplace(m, 0, width_ha, occ);
        }
        else
        {
            filling.emplace(m, occ, width_ha);
        }
        eigen = std::make_unique<FactoredOrbitals>(m);
        eps.resize({static_cast<std::size_t>(m)});
    }
    if (need_forces)
    {
        force = std::make_unique<ForceScratch3ob>(mesh ? 0 : m, 0);
        for (auto& axis : forces)
            axis.resize(n);
    }
    diag.resize(m);
    ao_shift.resize(m);
    const auto count = static_cast<std::size_t>(m);
    for (auto* matrix : {&h0, &s})
        matrix->resize({count, count});
    if (unpaired)
    {
        if (method.spin_w_ha().empty())
            throw std::invalid_argument("DFTB3: supply spin constants with set_spin before evaluating an open shell");
        auto& channel = spin.emplace(m, occ - unpaired, width_ha);
        bind_spin(channel.layout, method);
        channel.charge.resize(n);
        channel.diag.resize(m);
        channel.magnetic.resize(m);
        channel.eps.resize({count});
        channel.h.resize({count, count});
        channel.p.resize({count, count});
    }
    if (!mesh)
    {
        for (auto* matrix : {&h, &p})
            matrix->resize({count, count});
    }
}

// Atomic spin is a one-site block per atom. Both resolutions then use
// the same contraction, Mulliken differences and overlap derivative.
void Dftb3Density::bind_spin(ShellSpin& layout, const DFTB3& method) const
{
    layout.offset.assign(1, 0);
    layout.ao_shell.clear();
    layout.w_ev.clear();
    if (method.shell_resolved_spin())
    {
        for (int a = 0; a < n; ++a)
            layout.append(species[a], el[a]->n_ao, method.spin_w_ha());
        return;
    }
    collapse_spin_w_ev(method.spin_w_ha(), species, layout.w_ev);
    layout.shift.resize(n);
    for (int a = 0; a < n; ++a)
    {
        layout.offset.push_back(a + 1);
        layout.ao_shell.insert(layout.ao_shell.end(), el[a]->n_ao, a);
    }
}
} // namespace ATV::cpu::semiempirical::internal
