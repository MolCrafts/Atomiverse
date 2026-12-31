/// @file cpu/multiscale/internal/site_pairs.cpp
#include "atomiverse/cpu/multiscale/internal/site_pairs.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>

#include "atomiverse/cpu/neighbor/pair_list.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{

template <typename T>
const T* column(const Frame& frame, const ColKey<T>& key)
{
    const auto values = frame.span(key);
    if (values.cols() != 1 || frame.block(key.block).unset(key.key))
        throw std::invalid_argument("SitePairs: supply scalar atom tags and Cartesian coordinates");
    return values.data();
}

void check_image(const Box& box, const Vec3& image, const Vec3& owner)
{
    bool shifted = false;
    for (int d = 0; d < 3; ++d)
    {
        if (image[d] == owner[d])
            continue;
        if (!box.periodic()[d])
            throw std::invalid_argument("SitePairs: image differs from its owner on an open axis");

        // Recover the low part of image - owner (FastTwoSum) before subtracting
        // the lattice translation. A large period can otherwise hide a lost offset.
        const double length = box.length(d);
        const double high = image[d] - owner[d];
        const double low =
            std::abs(image[d]) >= std::abs(owner[d]) ? (image[d] - high) - owner[d] : (-owner[d] - high) + image[d];
        const double nearest = std::round(high / length);
        const double error = std::fma(-nearest, length, high) + low;

        // Forwarded images accumulate rounding at each hop. Bound the accepted
        // discrepancy both in Angstrom and as a fraction of one period.
        constexpr double eps = std::numeric_limits<StorageReal>::epsilon();
        constexpr double limit = std::max(1e-12, 1024 * eps);
        const double drift = 4 * eps * nearest * nearest;
        const double tolerance = std::min({drift * length, limit * length, limit});
        if (nearest == 0 || !(drift < 0.5) || !(std::abs(error) <= tolerance))
            throw std::invalid_argument("SitePairs: expected an integral periodic image shift");
        shifted = true;
    }
    if (!shifted)
        throw std::invalid_argument("SitePairs: a ghost must be a shifted copy of its owner");
}

} // namespace

SitePairs::SitePairs(std::span<const TagInt> tags, double cutoff, int capacity) : cutoff_(cutoff)
{
    if (tags.size() < 2 || tags.size() > 4096 || capacity < 1)
        throw std::invalid_argument("SitePairs: supply 2 to 4096 tags and positive bond capacity");
    if (!(cutoff > 0) || !(cutoff * cutoff > 0) || !std::isfinite(cutoff * cutoff))
        throw std::invalid_argument("SitePairs: supply a positive cutoff with a finite positive square");

    const auto n = static_cast<int>(tags.size());
    sites_.reserve(n);
    for (int i = 0; i < n; ++i)
        sites_.emplace_back(tags[i], i);
    std::ranges::sort(sites_);
    if (sites_.front().first < 0 ||
        std::ranges::adjacent_find(sites_, {}, &std::pair<TagInt, int>::first) != sites_.end())
        throw std::invalid_argument("SitePairs: supply unique nonnegative tags");

    owner_.resize(n);
    row_site_.resize(n);
    ranges_.resize(n);
    const int limit = std::min(capacity, n * (n - 1) / 2);
    pending_.resize(limit);
    bonds_.resize(limit);
}

int SitePairs::site(TagInt tag) const
{
    const auto it = std::ranges::lower_bound(sites_, tag, {}, &std::pair<TagInt, int>::first);
    if (it == sites_.end() || it->first != tag)
        throw std::invalid_argument("SitePairs: atom tag outside the fixed site order");
    return it->second;
}

void SitePairs::check_rows(const PairList& pairs, int total)
{
    const auto n = static_cast<int>(sites_.size());
    if (pairs.inum != n || (pairs.n_rows != n && pairs.n_rows != total) || pairs.ilist.size() < sites_.size() ||
        std::ssize(pairs.numneigh) < pairs.n_rows || std::ssize(pairs.firstneigh) < pairs.n_rows ||
        pairs.total_pairs < 0 || std::ssize(pairs.neighbors) < pairs.total_pairs)
        throw std::invalid_argument("SitePairs: incomplete half-list dimensions");
    if (!std::isfinite(pairs.cutoff) || pairs.cutoff < cutoff_)
        throw std::invalid_argument("SitePairs: declare a list covering the interaction cutoff");

    std::ranges::fill(row_site_, -1);
    for (int k = 0; k < n; ++k)
    {
        const int i = pairs.ilist[k];
        if (i < 0 || i >= n || row_site_[i] != -1)
            throw std::invalid_argument("SitePairs: list every owned center exactly once");
        row_site_[i] = k;
    }

    // A provider may concatenate thread buffers in a different order from ilist.
    // Only nonempty intervals participate in the partition of the neighbor array.
    auto end = ranges_.begin();
    for (int i = 0; i < pairs.n_rows; ++i)
    {
        const int start = pairs.firstneigh[i];
        const int count = pairs.numneigh[i];
        if (start < 0 || count < 0 || count > pairs.total_pairs - start || (i >= n && count != 0))
            throw std::invalid_argument("SitePairs: invalid half-list row");
        if (count != 0)
            *end++ = {start, start + count};
    }
    std::sort(ranges_.begin(), end);
    int cursor = 0;
    for (auto it = ranges_.begin(); it != end; ++it)
    {
        if (it->first != cursor)
            throw std::invalid_argument("SitePairs: overlapping or missing neighbor entries");
        cursor = it->second;
    }
    if (cursor != pairs.total_pairs)
        throw std::invalid_argument("SitePairs: inconsistent half-list entry count");
}

std::span<const SiteBond> SitePairs::resolve(const Frame& frame, const PairList& pairs)
try
{
    const auto n = static_cast<int>(sites_.size());
    const auto ghosts = frame.meta.get(kNGhost);
    const auto capacity = frame.meta.get(kNMax);
    if (frame.meta.get(kNLocal) != n || ghosts < 0 || capacity < n || capacity != frame.block("atoms").rows() ||
        ghosts > capacity - n)
        throw std::invalid_argument("SitePairs: supply the complete set of owners and valid image rows");
    const int total = frame.n_total();
    check_rows(pairs, total);
    if (!frame.box.is_orthorhombic())
        throw std::invalid_argument("SitePairs: expected an orthorhombic box");
    for (int d = 0; d < 3; ++d)
    {
        if (!std::isfinite(frame.box.length(d)) || (frame.box.periodic()[d] && frame.box.length(d) <= 2 * cutoff_))
            throw std::invalid_argument("SitePairs: periodic lengths must exceed twice the cutoff");
    }

    const auto* tags = column(frame, kAtom_tag);
    const auto* x = column(frame, kAtom_x);
    const auto* y = column(frame, kAtom_y);
    const auto* z = column(frame, kAtom_z);
    const auto position = [&](int row) { return Vec3{x[row], y[row], z[row]}; };
    std::ranges::fill(owner_, -1);
    for (int row = 0; row < total; ++row)
    {
        if (!std::isfinite(x[row]) || !std::isfinite(y[row]) || !std::isfinite(z[row]))
            throw std::invalid_argument("SitePairs: expected finite coordinates");
        const int i = site(tags[row]);
        if (row < n)
        {
            if (owner_[i] != -1)
                throw std::invalid_argument("SitePairs: duplicate owned atom tag");
            owner_[i] = row;
            row_site_[row] = i;
        }
        else
        {
            check_image(frame.box, position(row), position(owner_[i]));
        }
    }

    const double cutoff2 = cutoff_ * cutoff_;
    std::size_t size = 0;
    pairs.for_each_pair([&](int a, int b) {
        if (b < 0 || b >= total)
            throw std::invalid_argument("SitePairs: neighbor outside the active frame");
        // Match the native EAM cutoff: subtract in StorageReal, then widen.
        const Vec3 delta{x[b] - x[a], y[b] - y[a], z[b] - z[a]};
        const double r2 = delta.norm_squared();
        if (!(r2 > 0) || !std::isfinite(r2))
            throw std::invalid_argument("SitePairs: expected finite positive squared bond distances");
        if (r2 >= cutoff2)
            return;
        const int i = row_site_[a];
        const int j = b < n ? row_site_[b] : site(tags[b]);
        if (i == j || size == pending_.size())
            throw std::invalid_argument("SitePairs: self pair or insufficient bond capacity");
        pending_[size++] = i < j ? SiteBond{i, j, delta} : SiteBond{j, i, delta * -1};
    });

    auto active = std::span(pending_).first(size);
    const auto key = [](const SiteBond& bond) { return std::pair{bond.i, bond.j}; };
    std::ranges::sort(active, {}, key);
    if (std::ranges::adjacent_find(active, {}, key) != active.end())
        throw std::invalid_argument("SitePairs: duplicate interaction in the half list");
    bonds_.swap(pending_);
    return std::span(bonds_).first(size);
}
catch (const meta_error&)
{
    throw std::invalid_argument("SitePairs: supply valid Frame row counts");
}
catch (const column_error&)
{
    throw std::invalid_argument("SitePairs: supply atom tags and Cartesian coordinates on the Frame");
}

} // namespace ATV::cpu::multiscale::internal
