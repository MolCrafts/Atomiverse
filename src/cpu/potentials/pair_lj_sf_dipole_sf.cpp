/// @file cpu/potentials/pair_lj_sf_dipole_sf.cpp
/// @brief Resolve the radial tangents once per symmetric type pair.
#include "atomiverse/cpu/potentials/pair_lj_sf_dipole_sf.h"
#include "atomiverse/cpu/potentials/internal/lj_sf_dipole_sf.h"
#include <algorithm>
#include <limits>
#include <numeric>

namespace ATV::cpu
{
namespace
{
std::pair<int, int> type_pair(int i, int j)
{
    if (i > j)
        std::swap(i, j);
    if (i < 0 || j == std::numeric_limits<int>::max())
        throw std::invalid_argument("PairLJSFDipoleSF requires nonnegative types with a representable type count");
    return {i, j};
}
} // namespace

PairLJSFDipoleSF::PairLJSFDipoleSF(const std::vector<LJTypeCoeff>& coeffs, double cut_lj,
                                   std::optional<double> cut_coul, double scale)
    : PointDipolePair(coeffs, cut_lj, cut_coul), scale_(scale)
{
    if (!std::isfinite(scale))
        throw std::invalid_argument("PairLJSFDipoleSF requires a finite electrostatic scale");
    for (const auto& row : coeffs)
        rows_[type_pair(row.type_i, row.type_j)] = {scale, row.cutoff.value_or(this->cut_coul())};
}

std::pair<double, double> PairLJSFDipoleSF::electrostatics(int i, int j) const
{
    const auto types = type_pair(i, j);
    const auto found = rows_.find(types);
    const auto row = found == rows_.end() ? ElectrostaticRow{scale_, std::nullopt} : found->second;
    if (row.cutoff)
        return {row.scale, *row.cutoff};

    const auto diagonal = [this](int type) {
        const auto it = rows_.find({type, type});
        return it == rows_.end() ? cut_coul() : it->second.cutoff.value_or(cut_coul());
    };
    return {row.scale, std::midpoint(diagonal(types.first), diagonal(types.second))};
}

void PairLJSFDipoleSF::set_electrostatics(int i, int j, double scale, std::optional<double> cut_coul)
{
    require_configurable_();
    if (!std::isfinite(scale) || (cut_coul && (!std::isfinite(*cut_coul) || *cut_coul <= 0)))
        throw std::invalid_argument("PairLJSFDipoleSF needs a finite scale and positive finite radius");
    auto& row = rows_[type_pair(i, j)];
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
        count = std::max(count, entry.first.second + 1);
    table.build(count, true);
    const int n = table.n_types();
    const auto index = [n](int i, int j) { return static_cast<std::size_t>(i) * n + j; };
    tangents.resize(table.pairs().size());
    for (int i = 0; i < n; ++i)
    {
        for (int j = i; j < n; ++j)
        {
            const auto& lj = table(i, j);
            const auto [scale, radius] = electrostatics(i, j);
            Tangent tangent{0, radius * radius, 1 / radius, scale};
            if (lj.cut_lj > 0)
                tangent.edge_force = internal::LJSFDipoleSFKernel::edge_force(lj.epsilon, lj.sigma, lj.cut_lj, radius);
            tangents[index(i, j)] = tangent;
            tangents[index(j, i)] = tangent;
        }
    }
}
} // namespace ATV::cpu
