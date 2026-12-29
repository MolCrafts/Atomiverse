/// @file core/internal/charmm14.h
/// @brief Cutoff-free CHARMM endpoint terms and setup checks shared by CPU and GPU.
#pragma once

#include "atomiverse/core/dihedral_geom.h"
#include "atomiverse/core/lj_type_table.h"
#include "atomiverse/core/respa.h"
#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace ATV::internal
{

struct LJ14
{
    double a, b;
};

struct Charmm14
{
    std::vector<double> weight;
    std::vector<LJ14> pairs;
    int stride = 0;

    Charmm14() = default;
    Charmm14(size_t types, std::vector<double> weights, const std::vector<LJTypeCoeff>& rows)
    {
        if (weights.size() != types)
            throw std::invalid_argument("DihedralCharmm: supply one weight per type");
        bool active = false;
        for (double w : weights)
        {
            if (!(w >= 0 && w <= 1))
                throw std::invalid_argument("DihedralCharmm: weight outside [0,1]");
            active |= w > 0;
        }
        if (!active && rows.empty())
            return;
        std::set<std::pair<int, int>> seen;
        for (const auto& row : rows)
        {
            if (row.cutoff || !seen.insert(std::minmax(row.type_i, row.type_j)).second)
                throw std::invalid_argument("DihedralCharmm: supply unique cutoff-free LJ14 rows");
        }
        // The unshifted resolver needs a positive scale. Retain only A and B.
        LJTypeTable table(rows, 1);
        table.build(0, false);
        stride = table.n_types();
        for (const auto& p : table.pairs())
        {
            if (!std::isfinite(p.lj1) || !std::isfinite(p.lj2))
                throw std::invalid_argument("DihedralCharmm: LJ14 coefficient overflow");
            pairs.push_back({p.cut_lj > 0 ? p.lj3 : -1, p.lj4});
        }
        if (active)
            weight = std::move(weights);
    }

    template <class DihedralCharmm, class Pair, class PairLJCut, class PairCoulCut>
    static void check_plan(const auto& plan, const auto& frame, const auto& units, auto coulomb)
    {
        std::vector<const Charmm14*> weighted;
        // Each scheduled binding contributes, even when it borrows the same object.
        for (const auto& slot : plan.slots)
        {
            for (const auto& op : slot.ops)
            {
                if (auto* term = dynamic_cast<DihedralCharmm*>(op.component);
                    term && !term->set_.endpoint_.weight.empty())
                    weighted.push_back(&term->set_.endpoint_);
            }
        }
        if (weighted.empty())
            return;
        for (auto* component : plan.components())
        {
            if (auto* lj = dynamic_cast<PairLJCut*>(component))
            {
                if (lj->s14_ != 0)
                    throw std::invalid_argument("DihedralCharmm: set ordinary LJ 1-4 scale to zero");
            }
            else if (auto* coul = dynamic_cast<PairCoulCut*>(component))
            {
                const auto [excluded, k] = coulomb(*coul);
                if (!excluded || (k && *k != units.coulomb_constant()))
                {
                    throw std::invalid_argument("DihedralCharmm: exclude ordinary Coulomb 1-4 and use "
                                                "the run Coulomb constant");
                }
            }
            // NOLINTNEXTLINE(clang-analyzer-core.CallAndMessage): a plan lists no null component
            else if (dynamic_cast<Pair*>(component) || component->respa_term() == ATV::md::RespaTerm::pair)
            {
                throw std::invalid_argument("DihedralCharmm: cannot establish 1-4 exclusions for " + component->name());
            }
        }
        DihedralCharmm::check_endpoints(frame, weighted);
    }
};

/// Sum of split weights (e.g. nine ninths) without rounding, so that comparing
/// it with one needs no tolerance. `long double` would do on x86 only: it is no
/// wider than `double` on Apple Silicon and under MSVC.
struct WeightTotal
{
    double high = 0, low = 0;
    void add(double w)
    {
        const double sum = high + w;
        const double part = sum - high;
        low += (high - (sum - part)) + (w - part);
        high = sum;
    }
    [[nodiscard]] bool exceeds_one() const { return (high - 1) + low > 0; }
};

// Setup only. The ordered dihedral proves a length-three path. A direct
// edge or a common neighbor rules out a shortest distance of three.
struct CharmmGraph
{
    std::vector<std::vector<int>> edges;
    std::map<std::pair<int, int>, WeightTotal> totals;
    explicit CharmmGraph(int n) : edges(n) {}
    void bond(int i, int j)
    {
        edges.at(i).push_back(j);
        edges.at(j).push_back(i);
    }
    [[nodiscard]] bool linked(int i, int j) const
    {
        const auto& e = edges.at(i);
        return std::ranges::find(e, j) != e.end();
    }
    template <class Tag>
    void check(const Charmm14& params, int t, int i, int j, int k, int l, const int* types, const Tag* tags,
               const int* counts, const Tag* partners, int width)
    {
        const double w = params.weight.at(t);
        if (w == 0)
            return;
        int a = types[i];
        int b = types[l];
        if (a < 0 || b < 0 || a >= params.stride || b >= params.stride || params.pairs[a * params.stride + b].a < 0)
            throw std::invalid_argument("DihedralCharmm: missing LJ14 row for endpoint types");
        if (i == j || j == k || k == l || i == l || i == k || j == l || !linked(i, j) || !linked(j, k) ||
            !linked(k, l) || linked(i, l) ||
            std::any_of(edges[i].begin(), edges[i].end(), [&](int n) { return linked(n, l); }))
            throw std::invalid_argument("DihedralCharmm: expected a shortest three-bond path");
        auto shell = [&](int from, int to) {
            const auto* ns = counts + 3 * std::ptrdiff_t{from};
            if (ns[0] < 0 || ns[0] > ns[1] || ns[1] > ns[2] || ns[2] > width)
                return false;
            const auto* row = partners + static_cast<size_t>(from) * width;
            return std::count(row, row + ns[2], tags[to]) == 1 &&
                   std::find(row + ns[1], row + ns[2], tags[to]) != row + ns[2];
        };
        if (!shell(i, l) || !shell(l, i))
        {
            throw std::invalid_argument("DihedralCharmm: rebuild both endpoint "
                                        "shells with build_special_list()");
        }
        auto& total = totals[std::minmax(i, l)];
        total.add(w);
        if (total.exceeds_one())
            throw std::invalid_argument("DihedralCharmm: total endpoint weight exceeds one");
    }
};

struct Endpoint14
{
    double energy, dx, dy, dz, fx, fy, fz;
};

// fill() sets all three minimum-image bonds even for a singular angle.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline Endpoint14 charmm_endpoint(const dihedral_geom::Geometry& g, LJ14 p, double w, double qq)
{
    const double x = -(g.b1x + g.b2x + g.b3x);
    const double y = -(g.b1y + g.b2y + g.b3y);
    const double z = -(g.b1z + g.b2z + g.b3z);
    const double u = 1 / (x * x + y * y + z * z);
    const double s = u * u * u;
    const double c = qq * sqrt(u);
    const double f = w * u * (s * (12 * p.a * s - 6 * p.b) + c);
    return {w * (s * (p.a * s - p.b) + c), x, y, z, x * f, y * f, z * f};
}
} // namespace ATV::internal
