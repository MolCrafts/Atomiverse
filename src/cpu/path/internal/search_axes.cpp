#include "atomiverse/cpu/path/internal/search_axes.h"

#include <stdexcept>
#include <unordered_set>
#include <utility>

#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"

namespace ATV::cpu::path::internal
{

std::vector<size_t> free_axes(const Frame& f)
{
    const auto mobile = cpu::minimizer::internal::mobile_count(f, false);
    TagIndex rows;
    std::vector<std::array<bool, 3>> frozen(f.nlocal());
    const auto tags = std::as_const(f).span(kAtom_tag);
    for (int i = 0; i < f.nlocal(); ++i)
    {
        if (f.blocks.contains("fixed_axes") && !rows.emplace(tags[i], i).second)
            throw std::invalid_argument("Supply unique atom tags");
        if (mobile && f.span(ATV::minimizer::kAtomFixed)[i])
            frozen[i].fill(true);
    }
    if (f.blocks.contains("fixed_axes"))
    {
        const auto& block = f.block("fixed_axes");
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

} // namespace ATV::cpu::path::internal
