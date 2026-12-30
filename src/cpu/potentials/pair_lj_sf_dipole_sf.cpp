/// @file cpu/potentials/pair_lj_sf_dipole_sf.cpp
/// @brief Resolve the radial tangents once per symmetric type pair.
#include "atomiverse/cpu/potentials/pair_lj_sf_dipole_sf.h"
#include "atomiverse/cpu/potentials/internal/lj_sf_dipole_sf.h"
#include <algorithm>
#include <limits>
#include <numeric>

namespace ATV::cpu
{
PairLJSFDipoleSF::PairLJSFDipoleSF(const std::vector<LJTypeCoeff>& coeffs, double cut_lj,
                                   std::optional<double> cut_coul, double scale)
    : PointDipolePair(coeffs, cut_lj, cut_coul), scale_(scale)
{
    if (!std::isfinite(scale))
        throw std::invalid_argument("PairLJSFDipoleSF requires a finite electrostatic scale");
    for (const auto& row : coeffs)
        rows_[std::minmax(row.type_i, row.type_j)] = {scale, row.cutoff.value_or(this->cut_coul())};
}

void PairLJSFDipoleSF::set_electrostatics(int i, int j, double scale, std::optional<double> cut_coul)
{
    require_configurable_();
    if (i > j)
        std::swap(i, j);
    if (i < 0 || j == std::numeric_limits<int>::max() || !std::isfinite(scale) ||
        (cut_coul && (!std::isfinite(*cut_coul) || *cut_coul <= 0)))
        throw std::invalid_argument("PairLJSFDipoleSF needs valid types, a finite scale and positive finite radius");
    auto& row = rows_[{i, j}];
    row.scale = scale;
    if (cut_coul)
    {
        row.cutoff = cut_coul;
        double reach = default_reach();
        for (const auto& entry : rows_)
            reach = std::max(reach, entry.second.cutoff.value_or(this->cut_coul()));
        set_pair_cutoff_(reach);
    }
}

void PairLJSFDipoleSF::resolve_coefficients(int count, LJTypeTable& table, std::vector<Tangent>& tangents) const
{
    for (const auto& entry : rows_)
    {
        const int j = entry.first.second;
        if (j == std::numeric_limits<int>::max())
            throw std::invalid_argument("PairLJSFDipoleSF type count exceeds integer range");
        count = std::max(count, j + 1);
    }
    table.build(count, true);
    const int n = table.n_types();
    const auto index = [n](int i, int j) { return static_cast<std::size_t>(i) * n + j; };
    std::vector<double> diagonal(n, cut_coul());
    std::vector<std::optional<double>> radii(table.pairs().size());
    tangents.assign(table.pairs().size(), {0, 0, 0, scale_});
    for (const auto& [types, row] : rows_)
    {
        const auto [i, j] = types;
        if (i == j)
            diagonal[i] = row.cutoff.value_or(cut_coul());
        radii[index(i, j)] = row.cutoff;
        tangents[index(i, j)].scale = row.scale;
    }
    for (int i = 0; i < n; ++i)
    {
        for (int j = i; j < n; ++j)
        {
            const auto ij = index(i, j);
            const auto& lj = table(i, j);
            const double radius = radii[ij].value_or(std::midpoint(diagonal[i], diagonal[j]));
            auto& tangent = tangents[ij];
            tangent.coul_sq = radius * radius;
            tangent.inv_coul = 1 / radius;
            if (lj.cut_lj > 0)
                tangent.edge_force = internal::LJSFDipoleSFKernel(lj.epsilon, lj.sigma, lj.cut_lj, radius).edge_force();
            tangents[index(j, i)] = tangent;
        }
    }
}
} // namespace ATV::cpu
