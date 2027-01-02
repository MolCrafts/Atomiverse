/// @file cpu/observe/density.cpp
/// @brief Electron density grid evaluation:
///        rho(r) = sum_{mu,nu} P_{mu,nu} phi_mu(r) phi_nu(r).
///
/// Basis data comes from the canonical auto-generated STO-3G table
/// (`scf/basis_data/sto3g.h`), and grid-point evaluation uses the shared
/// `scf::eval_basis` (`scf/basis_eval.h`), as the cube writers do.

#include "atomiverse/cpu/observe/density.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

#include "../record/cube_grid.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/basis_eval.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/internal/basis_workspace.h"

namespace ATV::cpu
{

namespace
{

// Resolve the STO-3G shell list for the given geometry via the shared
// builder. Positions arrive in Angstrom; shells live in Bohr.
scf::ShellList sto3g_shells(const std::vector<int>& type_id, const std::vector<double>& x, const std::vector<double>& y,
                            const std::vector<double>& z)
{
    scf::AtomList atoms;
    atoms.atoms.resize(type_id.size());
    int n_electrons = 0;
    for (std::size_t i = 0; i < type_id.size(); ++i)
    {
        atoms.atoms[i].Z = type_id[i];
        atoms.atoms[i].pos[0] = x[i] * units::kAngstromInBohr;
        atoms.atoms[i].pos[1] = y[i] * units::kAngstromInBohr;
        atoms.atoms[i].pos[2] = z[i] * units::kAngstromInBohr;
        for (double coordinate : atoms.atoms[i].pos)
        {
            if (!std::isfinite(coordinate))
                throw std::invalid_argument("eval_density_grid: supply finite atom coordinates in Bohr");
        }
        n_electrons += type_id[i];
    }
    atoms.n_electrons = n_electrons;
    return scf::ShellList{atoms, scf::BasisSet::STO3G};
}

} // namespace

// ── eval_density_grid ─────────────────────────────────────────────────────────

DensityGrid eval_density_grid(const std::vector<int>& type_id, const std::vector<double>& x,
                              const std::vector<double>& y, const std::vector<double>& z, const double* P, int n_basis,
                              int nx, int ny, int nz, double padding)
{
    const auto total = recorder::internal::sample_count({nx, ny, nz});
    if (!P)
        throw std::invalid_argument("eval_density_grid: supply a density matrix");
    if (!std::isfinite(padding))
        throw std::invalid_argument("eval_density_grid: supply finite padding");
    if (type_id.empty() || x.size() != type_id.size() || y.size() != type_id.size() || z.size() != type_id.size())
    {
        throw std::invalid_argument("eval_density_grid: supply one position per atom and at least one "
                                    "atom");
    }

    // Throws for an element without STO-3G data.
    const scf::ShellList shell_list = sto3g_shells(type_id, x, y, z);
    if (shell_list.n_basis != n_basis)
    {
        throw std::invalid_argument("eval_density_grid: the density matrix has " + std::to_string(n_basis) +
                                    " basis functions but STO-3G gives " + std::to_string(shell_list.n_basis) +
                                    " for this geometry; only an STO-3G density can be sampled");
    }
    DensityGrid grid;

    // Grid bounds from atom positions + padding
    double min_x = std::numeric_limits<double>::max();
    double min_y = std::numeric_limits<double>::max();
    double min_z = std::numeric_limits<double>::max();
    double max_x = std::numeric_limits<double>::lowest();
    double max_y = std::numeric_limits<double>::lowest();
    double max_z = std::numeric_limits<double>::lowest();
    for (size_t i = 0; i < x.size(); ++i)
    {
        min_x = std::min(min_x, x[i]);
        min_y = std::min(min_y, y[i]);
        min_z = std::min(min_z, z[i]);
        max_x = std::max(max_x, x[i]);
        max_y = std::max(max_y, y[i]);
        max_z = std::max(max_z, z[i]);
    }
    min_x -= padding;
    min_y -= padding;
    min_z -= padding;
    max_x += padding;
    max_y += padding;
    max_z += padding;

    grid.nx = nx;
    grid.ny = ny;
    grid.nz = nz;
    grid.ox = min_x;
    grid.oy = min_y;
    grid.oz = min_z;
    grid.lx = std::max(max_x - min_x, 1e-6);
    grid.ly = std::max(max_y - min_y, 1e-6);
    grid.lz = std::max(max_z - min_z, 1e-6);

    for (double bound : {min_x, min_y, min_z, max_x, max_y, max_z})
    {
        if (!std::isfinite(bound * units::kAngstromInBohr))
            throw std::invalid_argument("eval_density_grid: padded bounds must be finite in Bohr");
    }
    // A single sample can span two finite bounds whose separation overflows in Bohr.
    if (!std::isfinite(grid.lx / nx * units::kAngstromInBohr) ||
        !std::isfinite(grid.ly / ny * units::kAngstromInBohr) || !std::isfinite(grid.lz / nz * units::kAngstromInBohr))
        throw std::invalid_argument("eval_density_grid: supply finite sample spacing in Bohr");

    const auto n = static_cast<size_t>(n_basis);
    if (n == 0 || n > grid.rho.max_size() / n)
        throw std::invalid_argument("eval_density_grid: density matrix is too large");
    grid.rho.assign(total, 0.0);
    std::vector<double> phi(n, 0.0);

    for (int ix = 0; ix < nx; ++ix)
    {
        const double rx = min_x + (static_cast<double>(ix) / nx) * grid.lx;
        const double rx_bohr = rx * units::kAngstromInBohr;
        for (int iy = 0; iy < ny; ++iy)
        {
            const double ry = min_y + (static_cast<double>(iy) / ny) * grid.ly;
            const double ry_bohr = ry * units::kAngstromInBohr;
            for (int iz = 0; iz < nz; ++iz)
            {
                const double rz = min_z + (static_cast<double>(iz) / nz) * grid.lz;
                const double rz_bohr = rz * units::kAngstromInBohr;

                // Evaluate all basis functions at this point (shared
                // evaluator -- same as the cube writers).
                for (size_t mu = 0; mu < n; ++mu)
                    phi[mu] = scf::eval_basis(shell_list.shells[mu], rx_bohr, ry_bohr, rz_bohr);

                // rho(r) = sum_{mu,nu} P_{mu,nu} phi_mu phi_nu
                double val = 0.0;
                for (size_t mu = 0; mu < n; ++mu)
                {
                    for (size_t nu = 0; nu < n; ++nu)
                        val += P[mu * n + nu] * phi[mu] * phi[nu];
                }

                if (!std::isfinite(val))
                    throw std::invalid_argument("eval_density_grid: nonfinite density sample");
                grid.rho[(static_cast<size_t>(ix) * ny + iy) * nz + iz] = val;
            }
        }
    }
    return grid;
}

} // namespace ATV::cpu
