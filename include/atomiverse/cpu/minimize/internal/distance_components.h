#pragma once

#include "atomiverse/core/minimize/distance.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include <map>
#include <utility>

namespace ATV::cpu::minimizer::internal
{
using ATV::minimizer::kDistanceReaction;
using ATV::minimizer::kProjectedGradient;
inline constexpr int dense_limit = 24;
inline bool positive(double v) { return v > 0 && std::isfinite(v); }

inline void validate_distance_parameters(const std::map<int, double>& targets, double scale, double max_step,
                                         double tolerance, int projections, int trials, bool has_angles = false)
{
    if ((targets.empty() && !has_angles) || !positive(scale) || !positive(max_step) || !positive(tolerance) ||
        tolerance >= 1 || projections < 1 || trials < 1)
    {
        throw std::invalid_argument("Supply constraint targets, positive step bounds, fractional "
                                    "tolerance and iteration budgets");
    }
    for (auto [type, d] : targets)
    {
        if (type < 0 || !positive(d) || !positive(d * d))
            throw std::invalid_argument("Use nonnegative bond types and finite positive distances");
    }
}

using DistanceGraph = std::vector<std::map<int, double>>;

// Bonds of the selected types as local rows. Fills mobile and coords too.
inline DistanceGraph distance_graph(Frame& f, const std::map<int, double>& targets, std::vector<int>& mobile,
                                    std::vector<Vec3>& coords)
{
    if (!f.has_bonded())
        throw std::invalid_argument("Add Frame bonded topology for the selected constraint types");
    const int n = f.nlocal();
    auto* const fixed = mobile_count(f, false) ? f.span(kAtomFixed).data() : nullptr;
    mobile.resize(n);
    coords.resize(n);
    const auto x = f.span(kAtom_x);
    const auto y = f.span(kAtom_y);
    const auto z = f.span(kAtom_z);
    const auto tags = std::as_const(f).span(kAtom_tag);
    const auto& index = f.meta.get(kTagIndex);
    const auto nb = f.span(kAtom_num_bond);
    const auto type = f.span(kAtom_bond_type);
    const auto partner = f.span(kAtom_bond_atom);
    DistanceGraph adj(n);
    auto unused = targets;
    for (int i = 0; i < n; ++i)
    {
        mobile[i] = !fixed || !fixed[i] ? 1 : 0;
        coords[i] = {x[i], y[i], z[i]};
        if (!std::isfinite(coords[i].norm_squared()))
            throw std::invalid_argument("Nonfinite initial coordinates");
        if (!index.contains(tags[i]) || index.at(tags[i]) != i)
            throw std::invalid_argument("Rebuild the Frame index with unique tags");
        if (nb[i] < 0 || nb[i] > type.cols() || nb[i] > partner.cols())
            throw std::invalid_argument("Invalid Frame bond count");
        for (int k = 0; k < nb[i]; ++k)
        {
            const auto rule = targets.find(type(i, k));
            if (rule == targets.end())
                continue;
            unused.erase(rule->first);
            auto it = index.find(partner(i, k));
            if (it == index.end() || it->second < 0 || it->second >= n || tags[it->second] != partner(i, k))
                throw std::invalid_argument("Missing distance constraint partner tag");
            const int j = it->second;
            if (i == j || adj[i].contains(j))
            {
                throw std::invalid_argument("Distance bonds require distinct endpoints and one target "
                                            "per pair");
            }
            adj[i][j] = adj[j][i] = rule->second;
        }
    }
    if (!unused.empty())
        throw std::invalid_argument("Add Frame bonds for each requested type");
    return adj;
}

// Three constrained lengths of a triangle with a mobile corner must close.
inline void require_triangles(const DistanceGraph& adj, const std::vector<int>& mobile, int i, int j, double d)
{
    for (auto [l, a] : adj[j])
    {
        if (l <= j || !adj[i].contains(l) || (!mobile[i] && !mobile[j] && !mobile[l]))
            continue;
        const double b = adj[i].at(l);
        if (d + a <= b || d + b <= a || a + b <= d)
            throw std::invalid_argument("Inconsistent or degenerate distance triangle");
    }
}

// Resolve Frame tags once, in the same component and edge order for both solvers.
template <class Edge>
void distance_components(Frame& f, const std::map<int, double>& targets, double tol, std::vector<int>& mobile,
                         std::vector<Vec3>& coords, std::vector<Edge>& edges, std::vector<int>& ends,
                         double& fixed_residual)
{
    const auto adj = distance_graph(f, targets, mobile, coords);
    const int n = f.nlocal();
    fixed_residual = 0;
    edges.clear();
    ends.clear();
    std::vector<bool> seen(n);
    std::vector<int> queue;
    for (int root = 0; root < n; ++root)
    {
        if (seen[root] || adj[root].empty())
            continue;
        const int start = static_cast<int>(edges.size());
        queue.clear();
        queue.push_back(root);
        seen[root] = true;
        int anchors = 0;
        for (size_t k = 0; k < queue.size(); ++k)
        {
            const int i = queue[k];
            anchors += mobile[i] ? 0 : 1;
            for (auto [j, d] : adj[i])
            {
                if (!seen[j])
                {
                    seen[j] = true;
                    queue.push_back(j);
                }
                if (i >= j)
                    continue;
                require_triangles(adj, mobile, i, j, d);
                if (!mobile[i] && !mobile[j])
                {
                    auto r = coords[i] - coords[j];
                    f.box.min_image(r[0], r[1], r[2]);
                    fixed_residual = std::max(fixed_residual, std::abs(r.norm() / d - 1));
                    if (fixed_residual > tol)
                        throw std::invalid_argument("Inconsistent fixed endpoints");
                    continue;
                }
                edges.push_back({i, j, d, {}});
            }
        }
        const int count = static_cast<int>(edges.size()) - start;
        // Trees rooted at at most one fixed atom have independent rows by leaf
        // elimination. Other graphs need an explicit numerical rank check.
        if (count > dense_limit && (anchors > 1 || count + 1 != static_cast<int>(queue.size())))
        {
            throw std::invalid_argument("Large distance components require a "
                                        "tree with at most one fixed atom");
        }
        if (count)
            ends.push_back(static_cast<int>(edges.size()));
    }
    for (auto key : {kDistanceReaction, kProjectedGradient})
    {
        if (f.has(key.block, key.key) && f.span(key).cols() != 3)
            throw std::invalid_argument("Use three-component distance output columns");
    }
}

inline void declare_distance_outputs(Frame& f)
{
    for (auto key : {kDistanceReaction, kProjectedGradient})
    {
        if (!f.has(key.block, key.key))
            f.block(key.block).insert(key.key, {ColDType::Acc, 3, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    }
}
} // namespace ATV::cpu::minimizer::internal
