/// @file cpu/multiscale/internal/overlap_weights.cpp
#include "atomiverse/cpu/multiscale/internal/overlap_weights.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::multiscale::internal
{

namespace
{

constexpr int width = 16;
constexpr int planes = width / 2 + 1;

} // namespace

AxialWeights axial_weights(std::span<const double> alpha)
{
    if (alpha.size() != width)
        throw std::invalid_argument("overlap_weights: expected 16 atomic fractions");

    // The pure regions supply one exterior slab on either side.
    std::array<double, width + 2> slab{1.};
    std::ranges::copy(alpha, slab.begin() + 1);
    for (int x = 0; x <= width; ++x)
    {
        if (!std::isfinite(slab[x + 1]) || slab[x] - slab[x + 1] < 1e-5)
            throw std::invalid_argument("overlap_weights: expected finite fractions decreasing by at least 1e-5");
    }

    AxialWeights table;
    for (int x = 0; x <= width; ++x)
    {
        table.atom_mass[x] = .5 * (slab[x] + slab[x + 1]);
        table.test_weight[x] = slab[x] - slab[x + 1];
        // Even planes coincide with coarse nodes. Odd planes bisect an edge.
        for (int i = x / 2; i <= (x + 1) / 2; ++i)
            table.interpolation[x * planes + i] = x % 2 ? .5 : 1.;
    }

    // Each of the four adjacent cells on either side contributes 2³/8
    // times its solid fraction to a node, including at periodic seams.
    for (std::size_t i = 0; i < width / 2; ++i)
        table.solid_fraction[i] = .5 * ((1 - alpha[2 * i]) + (1 - alpha[2 * i + 1]));
    for (int i = 0; i <= width / 2; ++i)
    {
        const double left = i == 0 ? 0. : table.solid_fraction[i - 1];
        const double right = i == width / 2 ? 1. : table.solid_fraction[i];
        table.node_mass[i] = 4 * (left + right);
    }
    return table;
}

OverlapWeights overlap_weights(std::span<const double> alpha, int ny, int nz)
{
    if (ny < 4 || ny > 24 || ny % 2 || nz < 4 || nz > 24 || nz % 2)
        throw std::invalid_argument("overlap_weights: expected even transverse sizes in [4, 24]");
    const auto axial = axial_weights(alpha);
    OverlapWeights table;
    const int area = ny * nz;
    const int coarse_y = ny / 2;
    const int coarse_z = nz / 2;
    const int atoms = (width + 1) * area;
    const int nodes = planes * (area / 4);
    table.atom_mass.reserve(atoms);
    table.test_weight.reserve(atoms);
    for (int x = 0; x <= width; ++x)
    {
        table.atom_mass.insert(table.atom_mass.end(), area, axial.atom_mass[x]);
        table.test_weight.insert(table.test_weight.end(), area, axial.test_weight[x]);
    }
    table.solid_fraction.assign(axial.solid_fraction.begin(), axial.solid_fraction.end());
    table.node_mass.reserve(nodes);
    for (double mass : axial.node_mass)
        table.node_mass.insert(table.node_mass.end(), area / 4, mass);

    // Tensor product with the two periodic transverse hats.
    table.interpolation.resize(static_cast<std::size_t>(atoms) * nodes);
    for (int x = 0; x <= width; ++x)
    {
        for (int y = 0; y < ny; ++y)
        {
            for (int z = 0; z < nz; ++z)
            {
                const int atom = (x * ny + y) * nz + z;
                const double transverse = 1. / ((1 + y % 2) * (1 + z % 2));
                for (int i = x / 2; i <= (x + 1) / 2; ++i)
                {
                    for (int j = y / 2; j <= (y + 1) / 2; ++j)
                    {
                        for (int k = z / 2; k <= (z + 1) / 2; ++k)
                        {
                            const int node = (i * coarse_y + j % coarse_y) * coarse_z + k % coarse_z;
                            table.interpolation[atom * nodes + node] = axial.interpolation[x * planes + i] * transverse;
                        }
                    }
                }
            }
        }
    }
    return table;
}

} // namespace ATV::cpu::multiscale::internal
