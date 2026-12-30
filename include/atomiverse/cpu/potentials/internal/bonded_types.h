#pragma once

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ATV::cpu::internal
{
/// One immutable partition per topology block. Each entry is
/// {Frame type, style ordinal, coefficient key within the style}.
class BondedTypes
{
    using Entry = std::array<int, 3>;

  public:
    explicit BondedTypes(std::vector<Entry> entries) : entries_(std::move(entries))
    {
        std::ranges::sort(entries_);
        int previous = -1;
        for (const auto& [id, owner, key] : entries_)
        {
            if (id < 0 || owner < 0 || key < 0 || id == previous)
                throw std::invalid_argument("bonded types require distinct IDs and nonnegative indices");
            previous = id;
        }
        dense_ = !entries_.empty() && static_cast<std::size_t>(previous) + 1 == entries_.size();
    }

    // Only a known foreign type is skipped. Send missing IDs through the
    // kernel's existing invalid-index path, including collective diagnostics.
    [[nodiscard]] std::optional<int> coefficient(int id, int style) const
    {
        if (id < 0)
            return id;
        const auto row = dense_ && static_cast<std::size_t>(id) < entries_.size()
                             ? entries_.begin() + id
                             : std::ranges::lower_bound(entries_, id, {}, [](const Entry& e) { return e[0]; });
        if (row == entries_.end() || (*row)[0] != id)
            return -1;
        if ((*row)[1] != style)
            return std::nullopt;
        return (*row)[2];
    }

    template <class Term>
    static void assign(std::shared_ptr<const BondedTypes> types, Term& term, int style)
    {
        if (!types || std::ranges::none_of(types->entries_, [style](const Entry& e) { return e[1] == style; }))
            throw std::invalid_argument("no bonded types for this style");
        if constexpr (requires { term.set_.cache_; })
        {
            term.set_.cache_.assign(std::move(types), style);
        }
        else
        {
            term.cache_.assign(std::move(types), style);
        }
    }

  private:
    std::vector<Entry> entries_;
    bool dense_;
};
} // namespace ATV::cpu::internal
