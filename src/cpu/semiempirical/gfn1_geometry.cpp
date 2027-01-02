/// @file src/cpu/semiempirical/gfn1_geometry.cpp
/// @brief GFN1 basis, geometry-dependent energy and analytic nuclear gradient.
#include "gfn1_geometry.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h"
#include "atomiverse/electronic/internal/gfn1_range.h"
#include "gfn1_halogen.h"
#include "gfn1_symmetry.h"
#include "gfn1_workspace.h"
#include "xtb_dispersion.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace ATV::cpu::semiempirical
{
namespace
{
using ATV::electronic::internal::kShortRangeBohr;

using basis_data::kGfn1D3a1;
using basis_data::kGfn1D3a2;
using basis_data::kGfn1D3k1;
using basis_data::kGfn1D3s6;
using basis_data::kGfn1D3s8;
using basis_data::kGfn1GExp;
using basis_data::kGfn1RepKExp;

using internal::basis::element_row;
using internal::basis::hscale_pair;

constexpr internal::PairTerms kPairTerms{kGfn1GExp, kGfn1D3k1, kGfn1RepKExp, kShortRangeBohr};

} // namespace

namespace internal
{
void prepare_basis(Gfn1System& sys, const int* type, int n_at, int charge, int multiplicity)
{
    sys.el.resize(static_cast<std::size_t>(n_at));
    BigInt n_elec = -static_cast<BigInt>(charge);
    BigInt capacity = 0;
    for (int a = 0; a < n_at; ++a)
    {
        sys.el[static_cast<std::size_t>(a)] = &element_row(type[a]);
        n_elec += sys.el[a]->n_val;
        capacity += 2 * static_cast<BigInt>(sys.el[a]->n_ao);
    }
    if (n_elec < 0 || n_elec > capacity)
        throw std::invalid_argument("GFN1: charge puts electron count outside orbital capacity");
    if (multiplicity < 1)
        throw std::invalid_argument("GFN1: multiplicity must be positive");
    sys.unpaired = multiplicity - 1;
    if (sys.unpaired > n_elec || (n_elec - sys.unpaired) % 2 != 0 || sys.unpaired > capacity - n_elec)
    {
        throw std::invalid_argument("GFN1: multiplicity incompatible with "
                                    "electron count or orbital capacity");
    }
    sys.n_occ = static_cast<int>((n_elec - sys.unpaired) / 2);

    place_shells(sys);
    // The parameter is for positive charge, q here is electron excess.
    for (auto& sh : sys.sh)
        sh.gam3 = -sh.gam3;
}

void update_geometry(Gfn1System& sys, const LaunchContext& rows, const StorageReal* x, const StorageReal* y,
                     const StorageReal* z, const int* type, double length, const std::array<double, 3>& field,
                     const XtbInput& input)
{
    sys.rows.read(rows, "GFN1");
    input.check(rows, sys.rows, length, sys.points);
    const cpu::internal::OpenPositions open(rows.frame);
    place_atoms(sys, x, y, z, type, length, kPairTerms, hscale_pair, field, sys.centered_dipoles);
}

} // namespace internal

double GFN1::Workspace::evaluate(const LaunchContext& ctx, const GFN1& method, bool want_grad)
{
    auto& f = ctx.frame;
    const int* type = f.span(kAtom_atomic_number);
    const int n_at = f.nlocal();
    if (invalid_basis)
        std::rethrow_exception(invalid_basis);
    if (n_at != thermal.sys.n_at || !std::equal(d3.z.begin(), d3.z.end(), type))
        throw std::runtime_error("GFN1: rebuild after changing species");
    auto& sys = thermal.sys;
    const auto& field = method.electric_field();
    double pair_energy = 0;
    if (lattice)
    {
        pair_energy = lattice->geometry(ctx, sys, d3, grad_ha_bohr, want_grad);
    }
    else
    {
        update_geometry(sys, ctx, f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z), type, length, field, input);
        if (thermal.solvent)
            thermal.solvent->update(ctx, d3.z, sys.xyz, want_grad);
        // q_at is electron excess. Its conjugate potential +F dot R enters
        // both the SCC Hamiltonian and the overlap derivative through out.V.
        // The remaining dipole about the AO midpoint is already in H0.
        for (int a = 0; a < n_at; ++a)
            thermal.field_shift[a] = std::inner_product(field.begin(), field.end(), sys.xyz[a].begin(), 0.);
    }
    thermal.solve(local ? *local : *ctx.runtime.exec.runtime, method.max_iter(), method.tol(), method.mix_beta(),
                  want_grad);
    if (lattice)
    {
        const auto& out = thermal.out;
        if (want_grad)
            lattice->gradient(sys, out.P, out.W, out.V, out.q, grad_ha_bohr);
        return (out.energy_eh + pair_energy) * units::kHartreeInEv;
    }
    const double e_rep = repulsive_energy(sys, kPairTerms);
    // The compact table lacks C and N. Use the full molecular BJ
    // references.
    const double e_disp = internal::molecular_dispersion(sys, d3, {kGfn1D3s6, kGfn1D3s8, kGfn1D3a1, kGfn1D3a2}, forces);
    if (want_grad)
    {
        const auto& out = thermal.out;
        nuclear_gradient(sys, out.P, out.W, out.V, out.q, type, kPairTerms, hscale_pair, grad_ha_bohr, field);
        if (thermal.solvent)
            thermal.solvent->add_gradient(sys.xyz, grad_ha_bohr);
    }
    if (halogen_bonds)
    {
        pair_energy = internal::halogen_bonds(sys, std::span(grad_ha_bohr).first(want_grad ? grad_ha_bohr.size() : 0));
    }
    if (want_grad)
    {
        internal::Gfn1Symmetry symmetry{};
        for (int k = 0; k < 3; ++k)
        {
            auto [lo, hi] =
                std::ranges::minmax_element(sys.xyz, [k](const auto& a, const auto& b) { return a[k] < b[k]; });
            symmetry.center[k] = 0.5 * ((*lo)[k] + (*hi)[k]);
        }
        // A uniform field can break the symmetry of the nuclear positions.
        unsigned group = field == std::array<double, 3>{} ? 0xff : 1;
        for (int i = 0; i < n_at && group != 1; ++i)
        {
            unsigned row = symmetry.matches(sys.xyz[i].data(), sys.xyz[i].data());
            for (int j : sys.rows[i])
            {
                if (type[i] == type[j])
                    row |= symmetry.matches(sys.xyz[i].data(), sys.xyz[j].data());
            }
            group &= row;
        }
        for (int a = 0; a < n_at; ++a)
        {
            for (int k = 0; k < 3; ++k)
                grad_ha_bohr[a][k] += thermal.q_at[a] * field[k] - forces[a][k];
        }
        for (int a = 0; a < n_at; ++a)
            symmetry.project(group, sys.xyz[a].data(), grad_ha_bohr[a].data());
    }
    return (thermal.out.energy_eh + e_rep + e_disp + pair_energy) * units::kHartreeInEv;
}

} // namespace ATV::cpu::semiempirical
