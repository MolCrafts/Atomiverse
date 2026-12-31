/// @file cpu/multiscale/internal/traction_ties.cpp
#include "atomiverse/cpu/multiscale/internal/traction_ties.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/multiscale/internal/traction_filter.h"
#include "atomiverse/cpu/multiscale/internal/traction_mesh.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{
template <typename T>
auto scalar(const Frame& frame, const ColKey<T>& key)
{
    try
    {
        const auto values = frame.span(key);
        if (values.cols() != 1 || frame.block(key.block).unset(key.key))
            throw std::invalid_argument("supply one value per row of " + std::string(key.key));
        return values;
    }
    catch (const column_error& error)
    {
        throw std::invalid_argument(error.what());
    }
}

void check_tags(const Frame& frame, std::span<const TagInt> atom)
{
    if (frame.box.periodic() != std::array{false, false, false} || !frame.blocks.contains("atoms"))
        throw std::invalid_argument("supply a complete nonperiodic frame for traction ties");
    try
    {
        const auto count = frame.meta.get(kNLocal);
        if (frame.meta.get(kNGhost) != 0 || count <= 0 || count > frame.block("atoms").rows() ||
            static_cast<std::size_t>(count) < atom.size() || frame.meta.get(kNMax) != frame.block("atoms").rows())
            throw std::invalid_argument("supply all traction atoms before decomposition");
    }
    catch (const meta_error& error)
    {
        throw std::invalid_argument(error.what());
    }
    const auto tags = scalar(frame, kAtom_tag);
    std::unordered_set<TagInt> available;
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (tags[i] < 0 || !available.insert(tags[i]).second)
            throw std::invalid_argument("supply unique nonnegative atom tags");
    }
    for (TagInt tag : atom)
    {
        if (!available.erase(tag))
            throw std::invalid_argument("select each traction atom by its tag at most once");
    }
}
} // namespace

void add_traction_ties(Frame& frame, std::span<const std::vector<int>> faces, std::span<const TagInt> atom,
                       std::span<const Vec3> point, double length)
{
    if (frame.blocks.contains("ties") || !frame.blocks.contains("nodes") || frame.block("nodes").rows() < 3)
        throw std::invalid_argument("supply reference nodes without existing ties");
    if (atom.empty() || atom.size() != point.size())
        throw std::invalid_argument("supply one traction site per selected atom and at least one atom");
    check_tags(frame, atom);
    std::vector<Vec3> positions(frame.block("nodes").rows());
    for (int d = 0; d < 3; ++d)
    {
        const auto axis = scalar(frame, fem::kNodePosition[d]);
        for (std::size_t i = 0; i < positions.size(); ++i)
        {
            if (!std::isfinite(axis[i]))
                throw std::invalid_argument("supply finite reference positions for traction ties");
            positions[i][d] = axis[i];
        }
    }

    const auto mesh = traction_mesh(positions, faces, point, length);
    const auto filtered = traction_weights(mesh);
    const auto width = static_cast<int>(mesh.rows.size());
    Block ties(static_cast<int>(atom.size()));
    ties.insert(kTieAtom.key, {.dtype = ColDType::Tag});
    ties.insert(kTieNodes.key, {.dtype = ColDType::Int, .cols = width});
    ties.insert(kTieWeights.key, {.dtype = ColDType::Acc, .cols = width});
    const auto tags = ties.span(kTieAtom);
    const auto nodes = ties.span(kTieNodes);
    const auto weights = ties.span(kTieWeights);
    const long double diameter = static_cast<long double>(length) / mesh.length;
    for (int t = 0; t < ties.rows(); ++t)
    {
        // Check the actual interpolation in the original coordinates. A
        // distant origin can obscure a small patch even with a good local solve.
        Vec3 site = Vec3::zeros();
        std::array<long double, 3> magnitude{};
        tags[t] = atom[t];
        for (int i = 0; i < width; ++i)
        {
            nodes(t, i) = mesh.rows[i];
            weights(t, i) = filtered[t * mesh.rows.size() + i];
            const Vec3& x = positions[nodes(t, i)];
            site = site + x * weights(t, i);
            for (int d = 0; d < 3; ++d)
                magnitude[d] += std::abs(static_cast<long double>(weights(t, i)) * x[d]);
        }
        for (int d = 0; d < 3; ++d)
        {
            // A rounded sum can match a distant site exactly and still hide
            // a moment defect. Bound the rounding of the products and sums.
            const long double error = (2.L * width + 1) * (std::numeric_limits<double>::epsilon() * magnitude[d] +
                                                           std::numeric_limits<double>::denorm_min());
            if (!(std::abs(site[d] - point[t][d]) + error <= 1e-10L * diameter))
                throw std::invalid_argument("unresolved traction site in frame coordinates");
        }
    }
    frame.blocks.emplace("ties", std::move(ties));
}

} // namespace ATV::cpu::multiscale::internal
