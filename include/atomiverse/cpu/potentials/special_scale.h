/// @file cpu/potentials/special_scale.h
/// @brief Shared special-bonds scaling table for pair styles.
///
/// Builds a per-owner sorted (partner_tag, scale) list from
/// `kAtom_nspecial` / `kAtom_special`. Scales multiply pair energy and force
/// (0 = skip, 0.5 = Amber 1–4, 1 = full).
///
/// Hot path: #scale_owner(local_i, partner_tag) — O(log k) binary search on
/// that owner's special list (k ≲ 10), no hash map.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::md
{

/// @brief Per-owner special-bond weight lookup.
class SpecialScaleTable
{
  public:
    /// @brief Partners of one owner whose weight is not 1, as (tag, weight) sorted by tag.
    using Partners = std::vector<std::pair<std::int64_t, double>>;

    /// @brief Set the weights of 1-2, 1-3 and 1-4 neighbours. The table follows at the next `rebuild`.
    /// @param weights Dimensionless factors of the pair term.
    void set_weights(const std::array<double, 3>& weights) { weights_ = weights; }
    /// @return The weights of 1-2, 1-3 and 1-4 neighbours.
    [[nodiscard]] const std::array<double, 3>& weights() const { return weights_; }

    void clear()
    {
        by_owner_.clear();
        tag_to_owner_.clear();
    }

    /// @return True when some weight differs from 1.
    [[nodiscard]] bool active() const { return weights_ != std::array<double, 3>{1.0, 1.0, 1.0}; }

    /// @return Different tags in the table: fewer than the rows it was built from when a tag repeats.
    [[nodiscard]] std::size_t tag_count() const { return tag_to_owner_.size(); }
    [[nodiscard]] bool contains(std::int64_t tag) const { return tag_to_owner_.contains(tag); }
    /// @return The row that owns the tag.
    /// @throws std::out_of_range for a tag that is not in the table.
    [[nodiscard]] int row_of(std::int64_t tag) const { return tag_to_owner_.at(tag); }
    /// @param i Row at the last `rebuild`.
    [[nodiscard]] const Partners& partners(int i) const { return by_owner_[static_cast<std::size_t>(i)]; }

    /// @brief Rebuild from topology of owner rows [0, n_owners).
    void rebuild(const Frame& f, int n_owners)
    {
        clear();
        if (!active() || n_owners <= 0)
            return;
        by_owner_.resize(static_cast<std::size_t>(n_owners));
        tag_to_owner_.reserve(static_cast<std::size_t>(n_owners) * 2);

        const auto nspecial = f.span(kAtom_nspecial);
        const auto special = f.span(kAtom_special);
        const TagInt* tag = std::as_const(f).span(kAtom_tag);

        for (int i = 0; i < n_owners; ++i)
        {
            tag_to_owner_[tag[i]] = i;
            auto& list = by_owner_[static_cast<std::size_t>(i)];
            list.clear();
            const int n12 = nspecial(i, 0);
            const int n13 = nspecial(i, 1);
            const int n14 = nspecial(i, 2);
            auto push = [&](int s, double scale) {
                if (scale == 1.0)
                    return;
                const std::int64_t tj = special(i, s);
                if (tj == tag[i])
                    return;
                list.emplace_back(tj, scale);
            };
            for (int s = 0; s < n12; ++s)
                push(s, weights_[0]);
            for (int s = n12; s < n13; ++s)
                push(s, weights_[1]);
            for (int s = n13; s < n14; ++s)
                push(s, weights_[2]);

            if (list.size() < 2)
                continue;
            std::ranges::sort(list, [](const auto& a, const auto& b) { return a.first < b.first; });
            // Prefer nearer tier if duplicate partners.
            std::size_t w = 0;
            for (std::size_t r = 0; r < list.size(); ++r)
            {
                if (w == 0 || list[w - 1].first != list[r].first)
                    list[w++] = list[r];
            }
            list.resize(w);
        }
    }

    /// @brief Follow a reordering of the owned rows without rebuilding the partner lists.
    /// @param tags Tag of every current row.
    /// @return False when a tag is new or repeated.
    [[nodiscard]] bool follow_rows(std::span<const TagInt> tags)
    {
        for (auto& entry : tag_to_owner_)
            entry.second = -1;
        for (std::size_t i = 0; i < tags.size(); ++i)
        {
            const auto it = tag_to_owner_.find(tags[i]);
            if (it == tag_to_owner_.end() || it->second != -1)
                return false;
            it->second = static_cast<int>(i);
        }
        return true;
    }

    /// @brief Scale for owner local index i and partner tag tj (default 1).
    [[nodiscard]] double scale_owner(int i, std::int64_t tj) const noexcept
    {
        if (static_cast<std::size_t>(i) >= by_owner_.size())
            return 1.0;
        const auto& list = by_owner_[static_cast<std::size_t>(i)];
        if (list.empty())
            return 1.0;
        // Linear scan for tiny k (typical ≲ 12) beats lower_bound overhead.
        if (list.size() <= 16)
        {
            for (const auto& p : list)
            {
                if (p.first == tj)
                    return p.second;
            }
            return 1.0;
        }
        auto lb = std::ranges::lower_bound(list, tj, {}, &std::pair<std::int64_t, double>::first);
        if (lb != list.end() && lb->first == tj)
            return lb->second;
        return 1.0;
    }

    /// @brief Scale for pair tags (ti,tj); default 1.0 when not special.
    [[nodiscard]] double scale(std::int64_t ti, std::int64_t tj) const
    {
        auto it = tag_to_owner_.find(ti);
        if (it == tag_to_owner_.end())
            return 1.0;
        return scale_owner(it->second, tj);
    }

  private:
    std::array<double, 3> weights_{1.0, 1.0, 1.0};
    std::vector<Partners> by_owner_;
    std::unordered_map<std::int64_t, int> tag_to_owner_;
};

} // namespace ATV::cpu::md
