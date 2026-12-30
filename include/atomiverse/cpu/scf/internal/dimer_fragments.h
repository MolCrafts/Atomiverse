/// @file cpu/scf/internal/dimer_fragments.h
/// @brief Two closed-shell fragments in Frame order, including charged monomers.
#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/group_mask.h"

namespace ATV::cpu::scf::internal
{
class DimerFragments
{
  public:
    DimerFragments(const Frame& dimer, std::array<int, 2> charges, const char* method) : dimer_(dimer)
    {
        if (!dimer.has("atoms", "group_mask"))
            throw std::invalid_argument(std::string(method) + ": set atoms.group_mask to 1 for A or 2 for B");
        const auto mask = dimer.span(kAtomGroupMask);
        if (!dimer.has("atoms", "atomic_number"))
            throw std::invalid_argument(std::string(method) + ": supply atoms.atomic_number for both fragments");
        const auto z = dimer.span(kAtom_atomic_number);
        std::array<std::int64_t, 2> electrons{-std::int64_t{charges[0]}, -std::int64_t{charges[1]}};
        auto& [monomer_a, monomer_b] = rows_;
        for (int i = 0; i < dimer.nlocal(); ++i)
        {
            const int fragment = mask[i];
            if (fragment != 1 && fragment != 2)
                throw std::invalid_argument(std::string(method) + ": set atoms.group_mask to 1 for A or 2 for B");
            if (z[i] < 1 || z[i] > 118)
                throw std::invalid_argument(std::string(method) + ": set atoms.atomic_number to 1 through 118");
            electrons[fragment - 1] += z[i];
            (fragment == 1 ? monomer_a : monomer_b).push_back(i);
        }
        if (monomer_a.empty() || monomer_b.empty())
        {
            throw std::invalid_argument(std::string(method) + ": atoms.group_mask must "
                                                              "select both fragments (1 and 2)");
        }

        for (const auto count : electrons)
        {
            if (count <= 0 || count % 2 != 0)
            {
                throw std::invalid_argument(std::string(method) +
                                            ": both fragments require positive even electron counts");
            }
        }
        if (electrons[0] + electrons[1] > std::numeric_limits<int>::max())
            throw std::invalid_argument(std::string(method) + ": total electron count exceeds the supported range");
    }

    [[nodiscard]] const std::vector<int>& rows(int fragment) const { return rows_.at(fragment); }

    /// @brief Build a sub-Frame from selected dimer rows (public Frame API).
    /// @param fragment Zero for A, one for B.
    /// @return New Frame with `idx.size()` atoms and the dimer's box.
    [[nodiscard]] Frame monomer(int fragment) const
    {
        const auto& dimer = dimer_;
        const auto& idx = rows_.at(fragment);
        const int n = static_cast<int>(idx.size());
        Frame sub(n);
        const auto sx = dimer.span(kAtom_x);
        const auto sy = dimer.span(kAtom_y);
        const auto sz = dimer.span(kAtom_z);
        const auto st = dimer.span(kAtom_atomic_number);
        auto dx = sub.span(kAtom_x);
        auto dy = sub.span(kAtom_y);
        auto dz = sub.span(kAtom_z);
        auto dt = sub.span(kAtom_atomic_number);
        for (int k = 0; k < n; ++k)
        {
            const int i = idx[static_cast<std::size_t>(k)];
            dx[k] = sx[i];
            dy[k] = sy[i];
            dz[k] = sz[i];
            dt[k] = st[i];
        }
        sub.box = dimer.box;
        return sub;
    }

  private:
    const Frame& dimer_;
    std::array<std::vector<int>, 2> rows_;
};
} // namespace ATV::cpu::scf::internal
