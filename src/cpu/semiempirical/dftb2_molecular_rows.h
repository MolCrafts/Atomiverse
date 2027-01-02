/// @file src/cpu/semiempirical/dftb2_molecular_rows.h
/// @brief Distinct molecular partners of each owned atom in a full image list.
#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{
// CommBrick has already resolved images of images. Keep first occurrences
// in provider order. With i stamped too, n-1 distinct local partners prove
// coverage. The caller evaluates distances on continuous owned positions.
// A finite-range interaction supplies row counts for the partners inside
// its cutoff. Coulomb terms require every other owner in each row.
template <class Error = std::runtime_error, class OwnerError = Error>
inline void molecular_partners(const LaunchContext& ctx, std::span<int> partners, std::span<int> seen,
                               const char* method, int image_rows = 0, std::span<int> cutoff_counts = {})
{
    const auto& md = ctx.runtime.md;
    const auto* list = md.full_pair_list;
    const int n = ctx.frame.nlocal();
    const int total = std::max(ctx.frame.n_total(), image_rows);
    const auto size = static_cast<std::size_t>(n);
    if (!list || list->inum != n || list->n_rows < n || list->ilist.size() < size || list->firstneigh.size() < size ||
        list->numneigh.size() < size || list->total_pairs < 0 ||
        static_cast<std::size_t>(list->total_pairs) > list->neighbors.size())
        throw Error(std::string(method) + " requires a full NeighborList covering the entire molecule");
    if (seen.size() != size || partners.size() != size * (size - 1) ||
        (!cutoff_counts.empty() && cutoff_counts.size() != size))
        throw std::logic_error(std::string(method) + ": prepare molecular rows for the current atom count");

    std::ranges::fill(seen, -1);
    // A full provider may permute centres. Each must occur exactly once.
    for (int ii = 0; ii < n; ++ii)
    {
        const int center = list->ilist[ii];
        if (center < 0 || center >= n || seen[center] != -1)
            throw Error(std::string(method) + ": invalid full NeighborList center");
        seen[center] = -2;
    }
    std::size_t count = 0;
    for (int i = 0; i < n; ++i)
    {
        const auto first = count;
        const int start = list->firstneigh[i];
        const int length = list->numneigh[i];
        if (start < 0 || length < 0 || start > list->total_pairs - length)
            throw Error(std::string(method) + ": invalid full NeighborList row");
        seen[i] = i;
        for (int k = start; k < start + length; ++k)
        {
            const int row = list->neighbors[k];
            if (row < 0 || row >= total)
                throw Error(std::string(method) + ": invalid neighbor index");
            if (row >= n && (!md.image_owner || md.image_owner_rows != total))
                throw Error(std::string(method) + " requires all atoms on one rank and current image owners");
            const int j = row < n ? row : md.image_owner[row];
            if (j < 0 || j >= n)
                throw OwnerError(std::string(method) + ": invalid neighbor owner");
            if (seen[j] != i)
            {
                seen[j] = i;
                partners[count++] = j;
            }
        }
        if (!cutoff_counts.empty())
        {
            cutoff_counts[i] = static_cast<int>(count - first);
        }
        else if (count - first != size - 1)
        {
            throw Error(std::string(method) + ": increase the full NeighborList cutoff to cover the entire molecule");
        }
    }
}
} // namespace ATV::cpu::semiempirical::internal::dftb2
