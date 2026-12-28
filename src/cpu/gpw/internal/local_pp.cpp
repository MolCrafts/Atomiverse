/// @file src/cpu/gpw/internal/local_pp.cpp
/// @brief GTH local short-range PP on the grid + its Hellmann-Feynman force.
///        See the header for why these two live together.

#include "atomiverse/cpu/gpw/internal/local_pp.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace ATV::cpu::gpw
{

using internal::GpwAtom;

namespace
{

// Orthorhombic minimum images separate by axis. Use grid.point to keep
// the same coordinate rounding as the other grid contractions.
std::array<std::vector<double>, 3> ionic_displacements(const UniformGrid& grid, const std::vector<GpwAtom>& atoms,
                                                       bool periodic)
{
    std::array<std::vector<double>, 3> disp;
    long stride = 1;
    for (int axis = 2; axis >= 0; --axis)
    {
        disp[axis].resize(atoms.size() * grid.n[axis]);
        for (int i = 0; i < grid.n[axis]; ++i)
        {
            double r[3];
            grid.point(i * stride, r);
            for (std::size_t a = 0; a < atoms.size(); ++a)
            {
                double d = r[axis] - atoms[a].pos[axis];
                if (periodic && grid.L[axis] > 0.0)
                    d -= grid.L[axis] * std::nearbyint(d / grid.L[axis]);
                disp[axis][a * grid.n[axis] + i] = d;
            }
        }
        stride *= grid.n[axis];
    }
    return disp;
}

} // namespace

std::vector<double> internal::ionic_density(const UniformGrid& grid, const std::vector<GpwAtom>& atoms, bool periodic,
                                            std::vector<double>* local)
{
    std::vector<double> density(grid.npts(), 0.0);
    if (local)
        local->assign(grid.npts(), 0.0);

    auto dist2 = ionic_displacements(grid, atoms, periodic);
    for (auto& axis : dist2)
    {
        for (double& d : axis)
            d *= d;
    }
    std::vector<double> norm(atoms.size());
    for (std::size_t a = 0; a < atoms.size(); ++a)
    {
        const double s2 = atoms[a].rloc * atoms[a].rloc;
        norm[a] = atoms[a].z_val * std::pow(2.0 * M_PI * s2, -1.5);
    }

    // Each row owns both outputs. Beyond t=1500 exp(-t/2) rounds
    // to zero even in subnormal FP64, so no physical cutoff is needed.
    const int ny = grid.n[1];
    const int nz = grid.n[2];
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < grid.n[0]; ++i)
    {
        for (int j = 0; j < ny; ++j)
        {
            const long start = (static_cast<long>(i) * ny + j) * nz;
            for (std::size_t a = 0; a < atoms.size(); ++a)
            {
                const auto& atom = atoms[a];
                const double s2 = atom.rloc * atom.rloc;
                const double xy = dist2[0][a * grid.n[0] + i] + dist2[1][a * ny + j];
                if (xy > 1500.0 * s2)
                    continue;
                for (int k = 0; k < nz; ++k)
                {
                    const double t = (xy + dist2[2][a * nz + k]) / s2;
                    if (t > 1500.0)
                        continue;
                    const double gaussian = std::exp(-0.5 * t);
                    density[start + k] += norm[a] * gaussian;
                    if (local && !atom.cloc.empty())
                    {
                        (*local)[start + k] +=
                            gaussian * local_polynomial<false>(atom.cloc.data(), atom.cloc.size(), t);
                    }
                }
            }
        }
    }
    return density;
}

void internal::add_ionic_grid_forces(const UniformGrid& grid, const std::vector<GpwAtom>& atoms, bool periodic,
                                     const std::vector<double>& v_es, const std::vector<double>* rho,
                                     std::vector<std::array<double, 3>>& forces)
{
    const int ny = grid.n[1];
    const int nz = grid.n[2];
    const auto disp = ionic_displacements(grid, atoms, periodic);
#pragma omp parallel for schedule(static)
    for (std::size_t A = 0; A < atoms.size(); ++A)
    {
        const auto& a = atoms[A];
        const double s2 = a.rloc * a.rloc;
        const double inv_s2 = 1.0 / s2;
        const double norm = a.z_val * std::pow(2.0 * M_PI * s2, -1.5);
        const bool local = (rho != nullptr) && !a.cloc.empty();
        std::array<double, 3> core{};
        std::array<double, 3> pp{};
        // Both derivatives share the Gaussian and its FP64 underflow bound.
        for (int i = 0; i < grid.n[0]; ++i)
        {
            for (int j = 0; j < ny; ++j)
            {
                const double x = disp[0][A * grid.n[0] + i];
                const double y = disp[1][A * ny + j];
                const double xy = x * x + y * y;
                if (xy > 1500.0 * s2)
                    continue;
                const long start = (static_cast<long>(i) * ny + j) * nz;
                for (int z = 0; z < nz; ++z)
                {
                    const double d[3] = {x, y, disp[2][A * nz + z]};
                    const double t = (xy + d[2] * d[2]) / s2;
                    if (t > 1500.0)
                        continue;
                    const double gaussian = std::exp(-0.5 * t);
                    const long g = start + z;
                    const double vg = v_es[g] * (norm * gaussian) / s2;
                    for (int k = 0; k < 3; ++k)
                        core[k] += vg * d[k];
                    if (!local || (*rho)[g] == 0.0)
                        continue;
                    const double dvdt = gaussian * local_polynomial<true>(a.cloc.data(), a.cloc.size(), t);
                    const double cc = (*rho)[g] * dvdt * 2.0 * inv_s2;
                    for (int k = 0; k < 3; ++k)
                        pp[k] += cc * d[k];
                }
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            forces[A][k] += grid.weight() * core[k];
            forces[A][k] += grid.weight() * pp[k];
        }
    }
}

} // namespace ATV::cpu::gpw
