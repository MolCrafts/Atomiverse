/// @file src/cpu/semiempirical/dftb2_point_charges.cpp
/// @brief Molecular embedding geometry and signed charges.
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "dftb2_workspace.h"
#include "dftb_molecular_rows.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::semiempirical
{
void DFTB2::set_point_charges(std::vector<std::array<StorageReal, 3>> positions, std::vector<StorageReal> charges)
{
    if (positions.size() != charges.size())
        throw std::invalid_argument("DFTB2: supply one point charge [e] per position [Å]");
    if (!charges.empty() && (boundary_ != DftbBoundary::cluster || range_separation_))
        throw std::invalid_argument("DFTB2: point charges require boundary=cluster without long-range exchange");
    const auto finite = [](StorageReal value) { return std::isfinite(value); };
    for (const auto& row : positions)
    {
        if (!std::ranges::all_of(row, finite))
            throw std::invalid_argument("DFTB2: point charge positions must be finite [Å]");
    }
    if (!std::ranges::all_of(charges, finite))
        throw std::invalid_argument("DFTB2: point charges must be finite [e]");
    if (positions == point_charge_positions_ && charges == point_charges_)
        return;
    if (positions != point_charge_positions_)
    {
        auto sorted = positions;
        std::ranges::sort(sorted);
        if (std::ranges::adjacent_find(sorted) != sorted.end())
            throw std::invalid_argument("DFTB2: coincident point charges need distinct positions");
    }
    if (charges.empty() != point_charges_.empty())
        workspace_->spin_species.clear();
    point_charge_positions_ = std::move(positions);
    point_charges_ = std::move(charges);
    reset_predictor();
    invalidate_results();
}
} // namespace ATV::cpu::semiempirical

namespace ATV::cpu::semiempirical::internal
{
MolecularRows::MolecularRows(int atoms, const std::array<const StorageReal*, 3>& xyz,
                             std::span<const std::array<StorageReal, 3>> sites)
    : context_(nullptr)
{
    if (atoms <= 0 || sites.size() + atoms > static_cast<std::size_t>(std::numeric_limits<int>::max() / atoms))
        throw std::invalid_argument("DFTB2: too many point charges for the molecular NeighborList");
    const int count = static_cast<int>(sites.size());
    Frame positions(atoms + count);
    positions.box = Box{};
    positions.set_nlocal(atoms);
    positions.set_nghost(count);
    double diameter2 = 0.;
    const std::array columns{positions.span(kAtom_x), positions.span(kAtom_y), positions.span(kAtom_z)};
    for (int k = 0; k < 3; ++k)
    {
        auto* column = columns[k].data();
        std::copy_n(xyz[k], atoms, column);
        for (int i = 0; i < count; ++i)
            column[atoms + i] = sites[i][k];
        const auto [lo, hi] = std::minmax_element(column, column + atoms + count);
        const double width = *hi - *lo;
        diameter2 += width * width;
    }
    if (!std::isfinite(diameter2))
        throw std::invalid_argument("DFTB2: point charge distance outside numerical range");
    Context runtime;
    auto& provider = provider_.emplace(std::sqrt(diameter2) * 1.001 + .01, .01);
    provider.configure_lists(false, true);
    provider.build({runtime, positions});
    provider.launch({runtime, positions});
    external_ = runtime.md.full_pair_list;
    provider.destroy({runtime, positions});
    if (!external_ || external_->inum != atoms || external_->total_pairs != atoms * (atoms + count - 1))
        throw std::runtime_error("DFTB2: incomplete point charge NeighborList");
}
} // namespace ATV::cpu::semiempirical::internal
