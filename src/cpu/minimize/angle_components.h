#pragma once

#include "../../core/bias/geometry.h"
#include "../../core/minimize/wilson_fragments.h"
#include "atomiverse/cpu/minimize/internal/distance_components.h"
#include <set>

namespace ATV::cpu::minimizer::internal
{
// Use atan2 and the plane normal even when cos(theta) rounds to +/-1.
// A directionless plane is an error for constraints, including frozen rows.
struct BendPlane
{
    double angle_normal([[maybe_unused]] const double positions[][3], const double* u, const double* v, double* n) const
    {
        dihedral_geom::cross(u[0], u[1], u[2], v[0], v[1], v[2], n[0], n[1], n[2]);
        using ATV::bias::internal::dot;
        const double area = std::sqrt(dot(n, n));
        if (!(area > 1e-12 * std::sqrt(dot(u, u)) * std::sqrt(dot(v, v))) || !std::isfinite(area))
            throw std::domain_error("Singular angle constraint plane");
        return area;
    }
};

inline double measure_angle(const Box& box, const Vec3& i, const Vec3& j, const Vec3& k, auto& bend)
{
    const double r[3][3] = {{i.x(), i.y(), i.z()}, {j.x(), j.y(), j.z()}, {k.x(), k.y(), k.z()}};
    ATV::bias::internal::Geometry geometry;
    auto image = [&](double& a, double& b, double& c) { box.min_image(a, b, c); };
    if (!ATV::bias::internal::evaluate(r, image, true, geometry, BendPlane{}) || !std::isfinite(geometry.value))
        throw std::domain_error("Invalid angle constraint legs");
    for (int d = 0; d < 3; ++d)
    {
        bend.leg[0][d] = geometry.offset[0][d];
        bend.leg[1][d] = geometry.offset[2][d];
        for (int a = 0; a < 3; ++a)
            bend.gradient[a][d] = geometry.gradient[a][d];
    }
    bend.value = geometry.value;
    return geometry.value;
}

// Selected angles are stored once, on the vertex. Group all active rows
// by connectivity so that components have disjoint atom and work ranges.
template <class Edge, class Bend>
void angle_components(const Frame& f, const std::map<int, double>& targets, double tol, const std::vector<int>& mobile,
                      const std::vector<Vec3>& x, std::vector<Edge>& edges, std::vector<Bend>& bends,
                      std::vector<int>& ends, double& fixed_residual)
{
    const auto num = f.span(kAtom_num_angle);
    const auto type = f.span(kAtom_angle_type);
    const auto partner = f.span(kAtom_angle_atom);
    const auto tags = f.span(kAtom_tag);
    const auto& index = f.meta.get(kTagIndex);
    const int n = f.nlocal();
    auto resolve = [&](TagInt tag) {
        auto it = index.find(tag);
        if (it == index.end() || it->second < 0 || it->second >= n || tags[it->second] != tag)
            throw std::invalid_argument("Missing angle constraint partner tag");
        return it->second;
    };
    auto unused = targets;
    bends.clear();
    for (int j = 0; j < n; ++j)
    {
        if (num[j] < 0 || num[j] > type.cols() || num[j] > partner.cols() / 2)
            throw std::invalid_argument("Invalid Frame angle count");
        std::set<std::pair<int, int>> seen;
        for (int a = 0; a < num[j]; ++a)
        {
            auto rule = targets.find(type(j, a));
            if (rule == targets.end())
                continue;
            unused.erase(rule->first);
            const int i = resolve(partner(j, 2 * a));
            const int k = resolve(partner(j, 2 * a + 1));
            if (i == j || i == k || j == k || !seen.emplace(std::min(i, k), std::max(i, k)).second)
                throw std::invalid_argument("Require three distinct atoms and one target per angle");
            if (!mobile[i] && !mobile[j] && !mobile[k])
            {
                Bend frozen{};
                double theta = measure_angle(f.box, x[i], x[j], x[k], frozen);
                fixed_residual = std::max(fixed_residual, std::abs(theta - rule->second));
                if (fixed_residual > tol)
                    throw std::invalid_argument("Inconsistent fixed angle");
                continue;
            }
            edges.push_back({i, j, rule->second, {}});
            edges.back().bend = bends.size();
            bends.emplace_back().k = k;
        }
    }
    if (!unused.empty())
        throw std::invalid_argument("Add Frame angles for each requested type");

    struct Row
    {
        int count, atom[3];
    };
    std::vector<Row> rows;
    rows.reserve(edges.size());
    for (const auto& e : edges)
        rows.push_back({e.bend ? 3 : 2, {e.i, e.j, e.bend ? bends[*e.bend].k : 0}});
    const auto roots = ATV::minimizer::internal::fragment_roots(n, rows);
    std::vector<int> cursor(n);
    for (const auto& e : edges)
        ++cursor[roots[e.i]];
    ends.clear();
    int total = 0;
    for (int& count : cursor)
    {
        if (count)
        {
            const int start = total;
            total += count;
            ends.push_back(total);
            count = start;
        }
    }
    std::vector<Edge> grouped(edges.size());
    for (auto& e : edges)
        grouped[cursor[roots[e.i]]++] = std::move(e);
    edges.swap(grouped);
    int start = 0;
    for (int end : ends)
    {
        // Stable grouping places bends after bonds within each component.
        if (end - start > dense_limit && edges[end - 1].bend)
            throw std::invalid_argument("Components with angles support at most 24 active constraints");
        start = end;
    }
}
} // namespace ATV::cpu::minimizer::internal
