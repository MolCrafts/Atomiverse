/// @file src/cpu/gpw/internal/gpw_geometry.cpp
/// @brief Basis functions, grids and tables of one geometry (see header).
#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/real_harmonics.h"
#include "atomiverse/cpu/gpw/basis_data/gapw_tables.h"
#include "atomiverse/cpu/gpw/internal/periodic.h"

namespace ATV::cpu::gpw::internal
{
namespace
{

/// The basis functions of all atoms in one list.
std::vector<GridBasisFunction> global_basis(const std::vector<GpwAtom>& atoms)
{
    std::vector<GridBasisFunction> all;
    for (const GpwAtom& atom : atoms)
        all.insert(all.end(), atom.basis.begin(), atom.basis.end());
    return all;
}

/// One term x^i y^j z^k of a real solid harmonic.
struct CartTerm
{
    int l[3];
    double w;
};
using Harmonic = std::vector<CartTerm>;

/// The 2l+1 real solid harmonics of each angular momentum. Their common scale
/// does not matter: it cancels in the energy.
const std::vector<std::vector<Harmonic>>& harmonics()
{
    static const std::vector<std::vector<Harmonic>> table = [] {
        constexpr int kMaxL = 6; // more than any GTH or MOLOPT basis has
        std::vector<std::vector<Harmonic>> shells;
        for (int l = 0; l <= kMaxL; ++l)
        {
            std::vector<Harmonic> shell;
            for (const auto& terms : real_solid_harmonics(l))
            {
                Harmonic harmonic;
                for (const auto& t : terms)
                    harmonic.push_back({{t.lx, t.ly, t.lz}, t.coeff});
                shell.push_back(std::move(harmonic));
            }
            shells.push_back(std::move(shell));
        }
        return shells;
    }();
    return table;
}

/// Column @p column of a contraction times one angular function, at @p center.
GridBasisFunction contracted_function(const GaussianBasisSet& set, int column, int l, const Harmonic& harmonic,
                                      const double center[3])
{
    GridBasisFunction function;
    for (int e = 0; e < set.nexp(); ++e)
    {
        const double alpha = set.exps[e];
        const double c = set.coef_at(e, column);
        if (c == 0.0)
            continue;
        // The power of alpha fixes the space of the contraction.
        const double norm = std::pow(2.0 * alpha / std::numbers::pi, 0.75) * std::pow(4.0 * alpha, 0.5 * l);
        for (const CartTerm& term : harmonic)
        {
            function.push_back(
                {alpha, {center[0], center[1], center[2]}, {term.l[0], term.l[1], term.l[2]}, c * norm * term.w});
        }
    }
    return function;
}
} // namespace

GpwAoBasis::GpwAoBasis(const std::vector<GpwAtom>& atoms, const double cell[3], bool periodic, double eps)
    : basis(global_basis(atoms)), radii(basis.size())
{
    for (std::size_t i = 0; i < basis.size(); ++i)
    {
        radii[i] = basis_function_radius(basis[i], eps);
        rmax = std::max(rmax, radii[i]);
    }
    pair_image_counts(cell, periodic, 2 * rmax, mimg);
}

GpwGeometry::GpwGeometry(std::vector<GpwAtom> geometry_atoms, std::array<double, 3> edges, double cutoff_ry, double eps,
                         bool periodic, GpwGridTables tables, int product_levels, double rel_cutoff,
                         double progression_factor, std::span<const double> subgrid_cutoffs_ry, bool commensurate,
                         bool mt_wrap_products)
    : atoms(std::move(geometry_atoms)), cell(edges), ao(atoms, cell.data(), periodic, eps)
{
    if (!subgrid_cutoffs_ry.empty() && product_levels == 1)
        throw std::invalid_argument("GPW explicit subgrid cutoffs require multiple grid levels");
    if (tables == GpwGridTables::products || tables == GpwGridTables::screened_products ||
        tables == GpwGridTables::compact_and_products)
    {
        product_grid = make_multigrid(cell.data(), cutoff_ry, product_levels, progression_factor, subgrid_cutoffs_ry,
                                      commensurate);
        product_rel_cutoff = rel_cutoff;
        products = build_products(product_grid, ao.basis, cell.data(), product_rel_cutoff, eps, periodic,
                                  tables == GpwGridTables::screened_products, mt_wrap_products);
        grid = product_grid.levels.front();
    }
    else
    {
        grid = make_uniform_grid(cell.data(), cutoff_ry);
    }
    if (tables == GpwGridTables::compact || tables == GpwGridTables::compact_and_products)
    {
        cbg = build_compact_basis_grid(grid, ao.basis, periodic, eps);
    }
    else if (tables == GpwGridTables::panels)
    {
        cbg = periodic_basis_panels(grid, ao.basis, eps);
    }
}

void GpwGeometry::assemble_bloch_grid(std::vector<electronic::KPoint> sampled, double eps)
{
    kpoints = std::move(sampled);
    if (product_grid.levels.empty())
    {
        kbg = build_kpoint_basis_grid(grid, ao.basis, kpoints, eps);
    }
    else
    {
        bloch_cell_phases = build_bloch_cell_phases(kpoints, products.cells);
    }
}

GpwAtom::GpwAtom(const double position[3], const GaussianBasis& orbitals, const GthPotential& pot, int atomic_number)
    : z_val(pot.zion), z(atomic_number), pos{position[0], position[1], position[2]}, rloc(pot.rloc), cloc(pot.cloc),
      nonlocal(pot.channels)
{
    expand_basis(orbitals);
}

GpwAtom::GpwAtom(const double position[3], molrs::Element species)
    : z_val(static_cast<int>(species)), z(static_cast<int>(species)), pos{position[0], position[1], position[2]}
{
    const auto& row = basis_data::dzvp_all(species);
    rloc = row.radius;
    expand_basis(row.orbitals);
}

void GpwAtom::expand_basis(const GaussianBasis& orbitals)
{
    for (const auto& set : orbitals.sets)
    {
        int column = 0;
        for (int l = set.lmin; l <= set.lmax; ++l)
        {
            for (int shell = 0; shell < set.nshell_l(l); ++shell, ++column)
            {
                for (const Harmonic& harmonic : harmonics()[l])
                {
                    GridBasisFunction function = contracted_function(set, column, l, harmonic, pos);
                    if (function.empty())
                        continue;
                    basis.push_back(std::move(function));
                    basis_l.push_back(l);
                }
            }
        }
    }
}

} // namespace ATV::cpu::gpw::internal
