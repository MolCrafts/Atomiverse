#include "atomiverse/cpu/frame/internal/search_axes.h"

#include <stdexcept>
#include <unordered_set>

#include "atomiverse/core/fixed_atoms.h"

namespace ATV::cpu::internal
{

std::optional<Span<const int>> fixed_atoms(const Frame& f, bool migrating)
{
    using ATV::minimizer::kAtomFixed;
    if (!f.has(kAtomFixed.block, kAtomFixed.key))
        return std::nullopt;
    if (migrating)
    {
        throw std::invalid_argument("atoms.fixed cannot migrate. Use a single "
                                    "rank or omit the column.");
    }
    const auto& column = f.block(kAtomFixed.block).columns().at(kAtomFixed.key);
    if (column.dtype() != ColDType::Int || column.cols() != 1)
        throw std::invalid_argument("Insert atoms.fixed with ColDType::Int and width 1.");
    const auto fixed = f.span(kAtomFixed);
    for (int i = 0; i < f.nlocal(); ++i)
        ATV::minimizer::internal::require_fixed_value(fixed[i]);
    return fixed;
}

std::vector<size_t> free_axes(const Frame& f)
{
    const auto fixed = fixed_atoms(f, false);
    const bool tagged = f.blocks.contains("fixed_axes");
    if (tagged && (!f.has("atoms", "tag") || f.block("atoms").unset("tag")))
        throw std::invalid_argument("Supply atoms.tag when using fixed_axes");
    TagIndex rows;
    std::vector<std::array<bool, 3>> frozen(f.nlocal());
    const auto tags = tagged ? f.span(kAtom_tag) : Span<const TagInt>{};
    for (int i = 0; i < f.nlocal(); ++i)
    {
        if (tagged && !rows.emplace(tags[i], i).second)
            throw std::invalid_argument("Supply unique atom tags");
        if (fixed && (*fixed)[i])
            frozen[i].fill(true);
    }
    if (tagged)
    {
        const auto& block = f.block("fixed_axes");
        if (block.columns().size() != axis_columns.size())
            throw std::invalid_argument("Supply only fixed_axes tag, fixed_x, fixed_y, fixed_z");
        for (const auto& key : axis_columns)
        {
            if (!f.has(key.block, key.key) || block.columns().at(key.key).cols() != 1 ||
                block.columns().at(key.key).dtype() != key.dtype)
            {
                throw std::invalid_argument("Supply integer fixed_axes columns "
                                            "tag, fixed_x, fixed_y, fixed_z");
            }
        }
        std::unordered_set<int> seen;
        for (int i = 0; i < block.rows(); ++i)
        {
            int tag = f.span(axis_columns[0])[i];
            if (!rows.contains(tag) || !seen.insert(tag).second)
                throw std::invalid_argument("Supply known, unique fixed_axes tags");
            for (int d = 0; d < 3; ++d)
            {
                int value = f.span(axis_columns[d + 1])[i];
                if (value != 0 && value != 1)
                    throw std::invalid_argument("Set fixed_axes to 0 or 1");
                if (value)
                    frozen[rows.at(tag)][d] = true;
            }
        }
    }
    std::vector<size_t> axes;
    for (size_t i = 0; i < frozen.size(); ++i)
    {
        for (size_t d = 0; d < 3; ++d)
        {
            if (!frozen[i][d])
                axes.push_back(3 * i + d);
        }
    }
    return axes;
}

} // namespace ATV::cpu::internal
