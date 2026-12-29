/// @file cpu/gpw/internal/dispersion_pairs.h
/// @brief Lattice sums of the pairwise dispersion models.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "atomiverse/cpu/gpw/internal/periodic.h"

namespace ATV::cpu::gpw::internal
{

/// @brief Visit the images of a pair within a cutoff.
/// @param same_atom Skip the home image, which is the atom itself.
/// @param cell Box lengths [Bohr].
/// @param m Half-count of images per axis.
/// @param cutoff2 Square of the cutoff [Bohr^2].
/// @param visit Called with the vector R_a - R_b - T and its square.
template <class Visit>
void for_each_image(const std::array<double, 3>& a, const std::array<double, 3>& b, bool same_atom,
                    const double cell[3], const int m[3], double cutoff2, Visit visit)
{
    for (int tx = -m[0]; tx <= m[0]; ++tx)
    {
        for (int ty = -m[1]; ty <= m[1]; ++ty)
        {
            for (int tz = -m[2]; tz <= m[2]; ++tz)
            {
                if (same_atom && tx == 0 && ty == 0 && tz == 0)
                    continue;
                const std::array<double, 3> r{a[0] - b[0] - tx * cell[0], a[1] - b[1] - ty * cell[1],
                                              a[2] - b[2] - tz * cell[2]};
                const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                if (r2 <= cutoff2)
                    visit(r, r2);
            }
        }
    }
}

/// @brief Energy of one pair and its derivative along the distance.
struct PairTerm
{
    double energy;
    double slope;
};

/// @brief Sum a pair law over all pairs and images. Coincident atoms are skipped.
/// @tparam Result Has `energy` [Hartree] and `forces` [Hartree/Bohr].
/// @param pos Positions [Bohr].
/// @param cell Box lengths [Bohr], used when periodic.
/// @param rcut Cutoff of a periodic sum [Bohr]; an isolated system has none.
/// @param law law(i, j) returns the function of the distance r and its square
///        that gives the PairTerm.
template <class Result, class Law>
Result sum_pairs(const std::vector<std::array<double, 3>>& pos, const double cell[3], bool periodic, double rcut,
                 Law law)
{
    Result res;
    res.forces.assign(pos.size(), {0.0, 0.0, 0.0});
    int m[3] = {0, 0, 0};
    double lengths[3] = {0.0, 0.0, 0.0};
    if (periodic)
    {
        std::copy_n(cell, 3, lengths);
        pair_image_counts(cell, true, rcut, m);
    }
    const double cutoff2 = periodic ? rcut * rcut : std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < pos.size(); ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            const auto pair = law(i, j);
            // Each image of an atom is met twice.
            const double count = i == j ? 0.5 : 1.0;
            for_each_image(pos[i], pos[j], i == j, lengths, m, cutoff2, [&](const std::array<double, 3>& R, double r2) {
                if (r2 < 1e-24)
                    return;
                const double r = std::sqrt(r2);
                const PairTerm term = pair(r, r2);
                res.energy += count * term.energy;
                for (int d = 0; d < 3; ++d)
                {
                    const double force = -term.slope * (R[d] / r) * count;
                    res.forces[i][d] += force;
                    if (i != j)
                        res.forces[j][d] -= force;
                }
            });
        }
    }
    return res;
}

} // namespace ATV::cpu::gpw::internal
