/// @file cpu/potentials/pair_lj_sf_dipole_sf.cpp
/// @brief Resolve the radial tangents once per symmetric type pair.
#include "atomiverse/cpu/potentials/pair_lj_sf_dipole_sf.h"
#include "atomiverse/cpu/potentials/internal/lj_sf_dipole_sf.h"
#include <algorithm>
#include <limits>
#include <numeric>

namespace ATV::cpu
{
PairLJSFDipoleSF::PairLJSFDipoleSF(std::vector<LJTypeCoeff> coeffs, double cut_lj, std::optional<double> cut_coul,
                                   double scale)
    : PointDipolePair(coeffs, cut_lj, cut_coul), scale_(scale)
{
    if (!std::isfinite(scale))
        throw std::invalid_argument("PairLJSFDipoleSF requires a finite electrostatic scale");
    for (const auto& row : coeffs)
        set_electrostatics(row.type_i, row.type_j, scale, row.cutoff.value_or(cut_coul_));
}

void PairLJSFDipoleSF::set_electrostatics(int i, int j, double scale, std::optional<double> cut_coul)
{
    require_configurable_();
    if (i > j)
        std::swap(i, j);
    if (i < 0 || j == std::numeric_limits<int>::max() || !std::isfinite(scale) ||
        (cut_coul && (!std::isfinite(*cut_coul) || *cut_coul <= 0)))
        throw std::invalid_argument("PairLJSFDipoleSF needs valid types, a finite scale and positive finite radius");
    const auto row = std::ranges::find_if(rows_, [=](const auto& r) { return r.i == i && r.j == j; });
    if (row == rows_.end())
        rows_.push_back({i, j, scale, cut_coul});
    else
    {
        row->scale = scale;
        if (cut_coul)
            row->cutoff = cut_coul;
    }
    double reach = std::max(table_.max_cutoff(), cut_coul_);
    for (const auto& entry : rows_)
        reach = std::max(reach, entry.cutoff.value_or(cut_coul_));
    set_pair_cutoff_(reach);
}

void PairLJSFDipoleSF::resolve_coefficients(int count)
{
    for (const auto& row : rows_)
        count = std::max(count, row.j + 1);
    table_.build(count, true);
    const int n = table_.n_types();
    const auto index = [n](int i, int j) { return static_cast<std::size_t>(i) * n + j; };
    std::vector<double> diagonal(n, cut_coul_);
    std::vector<std::optional<double>> radii(table_.pairs().size());
    tangents_.assign(table_.pairs().size(), {0, 0, 0, scale_});
    for (const auto& row : rows_)
    {
        if (row.i == row.j)
            diagonal[row.i] = row.cutoff.value_or(cut_coul_);
        radii[index(row.i, row.j)] = row.cutoff;
        tangents_[index(row.i, row.j)].scale = row.scale;
    }
    for (int i = 0; i < n; ++i)
    {
        for (int j = i; j < n; ++j)
        {
            const auto ij = index(i, j);
            const auto& lj = table_(i, j);
            const double radius = radii[ij].value_or(std::midpoint(diagonal[i], diagonal[j]));
            auto& tangent = tangents_[ij];
            tangent.coul_sq = radius * radius;
            tangent.inv_coul = 1 / radius;
            if (lj.cut_lj > 0)
                tangent.edge_force = internal::LJSFDipoleSFKernel(lj.epsilon, lj.sigma, lj.cut_lj, radius).edge_force();
            tangents_[index(j, i)] = tangent;
        }
    }
}
} // namespace ATV::cpu
