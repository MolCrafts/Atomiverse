/// @file src/cpu/semiempirical/nddo_pairs.cpp
#include "nddo_pairs.h"

#include "dftb2_molecular_rows.h"
#include "dftb_molecular_rows.h"

namespace ATV::cpu::semiempirical::internal
{
std::vector<int> nddo_partners(const Frame& frame)
{
    const auto n = static_cast<std::size_t>(frame.nlocal());
    if (n < 2)
        return {};
    MolecularRows rows(true, frame, nullptr);
    std::vector<int> partners(n * (n - 1));
    std::vector<int> seen(n);
    dftb2::molecular_partners(*rows.context(), partners, seen, "NDDO");
    // Sort the lower triangle for reproducible reductions and the triangular
    // integral cache. Compact in place after validating full coverage.
    std::size_t offset = 0;
    for (std::size_t i = 1; i < n; ++i)
    {
        for (int j : std::span(partners).subspan(i * (n - 1), n - 1))
        {
            if (static_cast<std::size_t>(j) < i)
                partners[offset++] = j;
        }
        std::ranges::sort(std::span(partners).subspan(offset - i, i));
    }
    partners.resize(offset);
    return partners;
}

NddoPairs::NddoPairs(const NDDOSystem& system, const StorageReal* x, const StorageReal* y, const StorageReal* z,
                     std::span<const int> retained)
    : rows_(retained.empty() ? std::span<const int>(system.partners) : retained)
{
    const auto n = system.atoms.size();
    if (rows_.size() == n * (n - 1) / 2)
        return;
    if (!x || !y || !z || !rows_.empty())
        throw std::runtime_error("NDDO requires complete molecular NeighborList rows");
    Frame positions(static_cast<LocalInt>(n));
    std::copy_n(x, n, positions.span(kAtom_x).data());
    std::copy_n(y, n, positions.span(kAtom_y).data());
    std::copy_n(z, n, positions.span(kAtom_z).data());
    local_ = nddo_partners(positions);
    rows_ = local_;
}
} // namespace ATV::cpu::semiempirical::internal
