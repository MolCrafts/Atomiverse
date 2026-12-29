#include "atomiverse/cpu/minimize/internal/search_axes.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace ATV::cpu::minimizer::internal
{
void SearchAxes::build(const Frame& f, bool migrating)
{
    bits_.clear();
    const auto mobile = mobile_count(f, migrating);
    const bool axes = f.blocks.contains("fixed_axes");
    if (!mobile && !axes)
        return;

    const int n = f.nlocal();
    bits_.assign(n, 0);
    if (mobile)
    {
        const auto fixed = f.span(kAtomFixed);
        for (int i = 0; i < n; ++i)
            bits_[i] = fixed[i] ? 7 : 0;
    }
    free_ = 3 * mobile.value_or(n);
    if (!axes)
        return;
    if (migrating)
        throw std::invalid_argument("Use a single rank with fixed_axes");
    if (!f.has("atoms", "tag") || f.block("atoms").unset("tag"))
        throw std::invalid_argument("Supply atoms.tag when using fixed_axes");
    const auto& block = f.block("fixed_axes");
    if (block.columns().size() != axis_columns.size())
        throw std::invalid_argument("Supply only fixed_axes tag, fixed_x, fixed_y, fixed_z");
    for (const auto& key : axis_columns)
    {
        if (!f.has(key.block, key.key) || block.columns().at(key.key).cols() != 1 ||
            block.columns().at(key.key).dtype() != key.dtype)
            throw std::invalid_argument("Supply integer fixed_axes columns tag, fixed_x, fixed_y, fixed_z");
    }

    TagIndex rows;
    rows.reserve(n);
    const auto tags = f.span(kAtom_tag);
    for (int i = 0; i < n; ++i)
    {
        if (!rows.emplace(tags[i], i).second)
            throw std::invalid_argument("Supply unique atom tags for fixed_axes");
    }

    const auto tag = f.span(axis_columns[0]);
    const auto x = f.span(axis_columns[1]);
    const auto y = f.span(axis_columns[2]);
    const auto z = f.span(axis_columns[3]);
    for (int i = 0; i < block.rows(); ++i)
    {
        const auto it = rows.find(tag[i]);
        if (it == rows.end())
            throw std::invalid_argument("Supply known, unique fixed_axes tags");
        if (static_cast<unsigned>(x[i] | y[i] | z[i]) > 1)
            throw std::invalid_argument("Set fixed_axes to 0 or 1");
        auto& lock = bits_[it->second];
        const auto flags = static_cast<unsigned char>(x[i] | (y[i] << 1) | (z[i] << 2));
        if (!lock)
            free_ -= std::popcount(flags);
        lock |= flags;
        rows.erase(it);
    }
}

void SearchAxes::require_independent_wrapping(const Frame& frame) const
{
    if (!frame.box.is_orthorhombic() && std::ranges::any_of(bits_, [](auto b) { return b != 0 && b != 7; }))
        throw std::invalid_argument("Use an orthorhombic box when wrapping partially locked fixed_axes");
}

std::vector<std::size_t> free_axes(const Frame& f)
{
    SearchAxes mask;
    mask.build(f, false);
    std::vector<std::size_t> axes;
    axes.reserve(mask.free_count(f.nlocal()));
    const auto* bits = mask.data();
    for (int i = 0; i < f.nlocal(); ++i)
    {
        for (int d = 0; d < 3; ++d)
        {
            if (!bits || !(bits[i] & (1 << d)))
                axes.push_back(std::size_t{3} * i + d);
        }
    }
    return axes;
}
} // namespace ATV::cpu::minimizer::internal
