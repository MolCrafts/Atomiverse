#pragma once

#include "atomiverse/cpu/replica/replica_set.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace ATV::cpu::path::internal
{
// Only reorder the detached state. Live MD programs retain their own row layout.
inline Frame replica_snapshot(const ReplicaSet* band, int index, const std::vector<TagInt>& tags)
{
    if (!band || index < 0 || index >= band->size())
        throw std::out_of_range("Replica exchange: run successfully before reading a valid slot index");
    const Frame& source = band->frame(index);
    const int n = source.nlocal();
    if (tags.size() != static_cast<std::size_t>(n))
        throw std::runtime_error("Replica exchange: slot atom count changed");
    Frame copy(source);
    const bool ghosts = copy.nghost() != 0;
    if (ghosts)
        copy.set_nghost(0);
    if (!std::equal(tags.begin(), tags.end(), source.span(kAtom_tag).data()))
    {
        if (!copy.restore_import_order(tags.data(), n))
            throw std::runtime_error("Replica exchange: slot tags differ from input");
    }
    else if (ghosts)
    {
        copy.clear_tag_index();
        copy.rebuild_tag_index(0, n);
    }
    return copy;
}
} // namespace ATV::cpu::path::internal
