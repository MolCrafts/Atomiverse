/// @file cpu/multiscale/internal/whitney_patch.cpp
/// @brief Constrained Whitney projection on a face graph, with primal and dual cost bounds.
#include "atomiverse/cpu/multiscale/internal/whitney_patch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "compensated_sum.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{
using Field = std::vector<long double>;
using Triple = std::array<int, 3>;
constexpr auto eps = std::numeric_limits<long double>::epsilon();

struct Edge
{
    int row, plus, minus; // Incidence column of D. The exterior row is a zero multiplier.
};

struct Branch
{
    int child, parent, edge, sign;
};

struct Coupling
{
    int i, j;
    long double value;
};

struct Patch
{
    std::vector<Edge> edges;
    std::vector<Triple> sides;
    std::vector<Branch> tree;
    std::vector<int> chords;
    Field diagonal;
    std::vector<Coupling> couplings;
    long double aspect = 0;

    // The Whitney field for side i is the rotation of x - p_opposite divided
    // by twice the area. Split about the centroid. The second central moment
    // per unit area is sum(side length squared) / 36.
    void assemble(const DefectMesh& mesh, int face, const Triple& side)
    {
        const auto& v = mesh.faces()[face];
        std::array<std::array<long double, 2>, 3> h{};
        std::array<long double, 2> u{};
        std::array<long double, 2> w{};
        long double sum = 0;
        for (int a = 0; a < 2; ++a)
        {
            const long double origin = mesh.points()[v[0]][a];
            u[a] = mesh.points()[v[1]][a] - origin;
            w[a] = mesh.points()[v[2]][a] - origin;
            const auto d = u[a] - w[a];
            sum += u[a] * u[a] + w[a] * w[a] + d * d;
            h[0][a] = u[a] - 2 * w[a];
            h[1][a] = u[a] + w[a];
            h[2][a] = w[a] - 2 * u[a];
        }
        const auto det = u[0] * w[1] - u[1] * w[0];
        if (!std::isnormal(det) || !(det > 0 && sum / det < 1e-10L / eps))
            throw std::invalid_argument("Whitney patch needs resolved triangle metrics");
        aspect = std::max(aspect, sum / det);
        for (int i = 0; i < 3; ++i)
        {
            if (side[i] >= 0)
            {
                for (int j = i; j < 3; ++j)
                {
                    if (side[j] >= 0)
                    {
                        const auto m = (h[i][0] * h[j][0] + h[i][1] * h[j][1] + sum / 4) / (18 * det);
                        if (i == j)
                        {
                            diagonal[side[i]] += m;
                        }
                        else
                        {
                            const bool same = (v[i] < v[(i + 1) % 3]) == (v[j] < v[(j + 1) % 3]);
                            couplings.push_back({side[i], side[j], same ? m : -m});
                        }
                    }
                }
            }
        }
    }

    void multiply(const Field& x, Field& y) const
    {
        for (std::size_t e = 0; e < x.size(); ++e)
            y[e] = diagonal[e] * x[e];
        for (const auto& [i, j, value] : couplings)
        {
            y[i] += value * x[j];
            y[j] += value * x[i];
        }
    }

    // Fix chord values, then solve for the tree edges from leaves to roots.
    // With zero rhs this is a basis Z of ker(D), including loops around holes.
    void lift(const Field& free, Field& rhs, Field& x) const
    {
        for (std::size_t i = 0; i < chords.size(); ++i)
        {
            const int e = chords[i];
            x[e] = free[i];
            rhs[edges[e].plus] -= free[i];
            rhs[edges[e].minus] += free[i];
        }
        for (const auto& [child, parent, edge, sign] : std::views::reverse(tree))
        {
            x[edge] = sign * rhs[child];
            rhs[parent] += rhs[child];
        }
    }

    // D_tree^T lambda = y_tree determines a multiplier with zero root gauge.
    // The remaining mismatch is Z^T y, in the same chord order as lift().
    void project(const Field& y, Field& lambda, Field& residual) const
    {
        for (const auto& [child, parent, edge, sign] : tree)
            lambda[child] = lambda[parent] + sign * y[edge];
        for (std::size_t i = 0; i < chords.size(); ++i)
        {
            const int e = chords[i];
            residual[i] = y[e] - (lambda[edges[e].plus] - lambda[edges[e].minus]);
        }
    }
};

int closed_root(std::span<const double> curl)
{
    int positive = 0;
    int negative = 0;
    int plus = -1;
    int minus = -1;
    for (std::size_t f = 0; f < curl.size(); ++f)
    {
        if (curl[f] > 0)
        {
            ++positive;
            plus = static_cast<int>(f);
        }
        if (curl[f] < 0)
        {
            ++negative;
            minus = static_cast<int>(f);
        }
    }
    // Cancel opposite signs before adding another large circulation.
    // Scaling every term by the largest would hide a subnormal imbalance.
    auto gains = curl | std::views::filter([](double value) { return value > 0; });
    auto losses = curl | std::views::filter([](double value) { return value < 0; });
    auto gain = gains.begin();
    auto loss = losses.begin();
    CompensatedSum net;
    while (gain != gains.end() && loss != losses.end())
    {
        if (net.extended_value() > 0)
        {
            net.add(*loss++);
        }
        else
        {
            net.add(*gain++);
        }
    }
    for (; gain != gains.end(); ++gain)
        net.add(*gain);
    for (; loss != losses.end(); ++loss)
        net.add(*loss);

    const double remainder = net.value();
    if (remainder == 0)
        return 0;

    // Paired area transfers can round the owner's sum once to binary64.
    // Identify the sole opposite sign even when the two largest loads tie.
    // Rooting there enforces every non-owner constraint independently.
    const int owner = positive == 1 ? plus : (negative == 1 ? minus : -1);
    if (owner >= 0 && std::abs(remainder) <= 1e-12 * std::min(1., std::abs(curl[owner])))
    {
        net.add(-curl[owner]);
        if (-net.value() == curl[owner])
            return owner;
    }
    throw std::invalid_argument("Whitney patch requires balanced component circulations");
}

Patch topology(const DefectMesh& mesh, std::span<const int> faces, std::span<const double> curl, PatchBoundary boundary)
{
    const int n = static_cast<int>(faces.size());
    struct Trace
    {
        int row, face, slot;
    };
    std::vector<Trace> traces;
    traces.reserve(3 * faces.size());
    for (int f = 0; f < n; ++f)
    {
        for (int i = 0; i < 3; ++i)
        {
            if (mesh.neighbors()[faces[f]][i] >= 0)
                traces.push_back({mesh.face_edges()[faces[f]][i], f, i});
        }
    }
    std::ranges::sort(traces, [](Trace a, Trace b) { return a.row < b.row; });

    Patch patch;
    patch.sides.resize(faces.size(), {-1, -1, -1});
    auto& side = patch.sides;
    std::vector<bool> seen(faces.size() + 1);
    std::vector<bool> used;
    std::vector<int> order;
    order.reserve(faces.size());
    patch.tree.reserve(faces.size());
    patch.edges.reserve(traces.size());
    used.reserve(traces.size());
    seen[n] = true;
    // The exterior node is shared only by open cuts. Start a breadth-first
    // forest there so every cut is free, even two cuts on the same triangle.
    for (std::size_t i = 0; i < traces.size(); ++i)
    {
        const auto [row, f, k] = traces[i];
        const bool shared = i + 1 < traces.size() && traces[i + 1].row == row;
        if (!shared && boundary == PatchBoundary::Closed)
            continue;
        const int e = static_cast<int>(patch.edges.size());
        side[f][k] = e;
        int g = n;
        if (shared)
        {
            const auto& other = traces[++i];
            g = other.face;
            side[g][other.slot] = e;
        }
        const auto& v = mesh.faces()[faces[f]];
        const bool positive = v[k] < v[(k + 1) % 3];
        patch.edges.push_back(positive ? Edge{row, f, g} : Edge{row, g, f});
        used.push_back(!shared && !seen[f]);
        if (used.back())
        {
            seen[f] = true;
            order.push_back(f);
            patch.tree.push_back({f, n, e, positive ? 1 : -1});
        }
    }
    if (order.empty())
    {
        const int root = closed_root(curl);
        seen[root] = true;
        order.push_back(root);
    }
    for (std::size_t j = 0; j < order.size(); ++j)
    {
        const int f = order[j];
        for (int e : side[f])
        {
            if (e >= 0)
            {
                const auto& edge = patch.edges[e];
                const int g = edge.plus == f ? edge.minus : edge.plus;
                if (!seen[g])
                {
                    seen[g] = used[e] = true;
                    order.push_back(g);
                    patch.tree.push_back({g, f, e, edge.plus == g ? 1 : -1});
                }
            }
        }
    }
    for (std::size_t e = 0; e < used.size(); ++e)
    {
        if (!used[e])
            patch.chords.push_back(static_cast<int>(e));
    }

    patch.diagonal.resize(patch.edges.size());
    patch.couplings.reserve(3 * faces.size());
    for (int f = 0; f < n; ++f)
        patch.assemble(mesh, faces[f], side[f]);
    return patch;
}

long double dot(const Field& a, const Field& b) { return std::inner_product(a.begin(), a.end(), b.begin(), 0.L); }

// Conjugate gradients on Z^T M Z. Both Z and Z^T are tree sweeps, so even
// when the patch grows to the disk, storage stays linear in selected faces.
Field minimize(const Patch& patch, const Field& rhs)
{
    const auto k = patch.chords.size();
    Field x(patch.edges.size());
    Field y(x.size());
    Field lambda(rhs.size());
    Field work = rhs;
    Field free(k);
    Field r(k);
    Field direction(k);
    Field product(k);
    patch.lift(free, work, x);
    if (!k)
        return x;
    patch.multiply(x, y);
    patch.project(y, lambda, r);
    long double norm = dot(r, r);
    const auto tolerance = 1e-30L * dot(rhs, rhs);
    direction = r;
    for (std::size_t step = 0; norm > tolerance && step < 4 * k + 32; ++step)
    {
        std::ranges::fill(work, 0);
        patch.lift(direction, work, x);
        patch.multiply(x, y);
        patch.project(y, lambda, product);
        const auto curvature = dot(direction, product);
        if (!(curvature > 0) || !std::isfinite(curvature))
            throw std::invalid_argument("Whitney patch unresolved projection curvature");
        const auto alpha = norm / curvature;
        for (std::size_t i = 0; i < k; ++i)
        {
            free[i] -= alpha * direction[i];
            r[i] -= alpha * product[i];
        }
        const auto next = dot(r, r);
        const auto beta = next / norm;
        for (std::size_t i = 0; i < k; ++i)
            direction[i] = r[i] + beta * direction[i];
        norm = next;
    }
    // The recurrence is only a stopping hint. Check the rounded field below.
    work = rhs;
    patch.lift(free, work, x);
    return x;
}

WhitneyPatch certify(const Patch& patch, Field x, std::span<const double> curl, long double scale)
{
    WhitneyPatch result{};
    result.edges.reserve(x.size());
    for (std::size_t e = 0; e < x.size(); ++e)
    {
        const auto raw = x[e] * scale;
        if (!(std::abs(raw) <= std::numeric_limits<double>::max()))
            throw std::invalid_argument("Whitney patch unrepresentable edge integral");
        const auto value = static_cast<double>(raw);
        if (value != 0)
            result.edges.push_back({patch.edges[e].row, value});
        x[e] = value / scale;
    }

    // Check D x on the actual binary64 output. Include possible rounding of
    // the paired owner load in both problems, even when a cut can absorb it.
    long double rho = 0;
    for (std::size_t f = 0; f < curl.size(); ++f)
    {
        CompensatedSum error;
        error.add(-curl[f]);
        for (int e : patch.sides[f])
        {
            if (e >= 0)
                error.add((patch.edges[e].plus == static_cast<int>(f) ? x[e] : -x[e]) * scale);
        }
        const auto residual = std::abs(error.value());
        if (!(residual <= 1e-12L * std::min(scale, std::max(1.L, std::abs(static_cast<long double>(curl[f]))))))
            throw std::invalid_argument("Whitney patch could not represent a face circulation");
        rho += residual / scale + std::numeric_limits<double>::epsilon() * (std::abs(curl[f]) / scale);
    }
    rho *= 2;

    Field y(x.size());
    Field lambda(curl.size() + 1);
    Field projected(patch.chords.size());
    patch.multiply(x, y);
    patch.project(y, lambda, projected);
    long double lambda_max = 0;
    long double mismatch = 0;
    for (auto value : lambda)
        lambda_max = std::max(lambda_max, std::abs(value));
    for (std::size_t e = 0; e < x.size(); ++e)
    {
        const auto& edge = patch.edges[e];
        const auto q = y[e] - (lambda[edge.plus] - lambda[edge.minus]);
        mismatch += q * q;
    }
    if (!(mismatch <= 1e-22L))
        throw std::invalid_argument("Whitney patch unresolved dual residual");

    // On a reference right triangle the mass spectrum lies in [1/6,1/2].
    // The affine distortion is at most R = sum(side²)/det, with at most two
    // cells per edge. Thus ||M|| <= R and ||M^-1|| <= 6R, also on principal
    // submatrices. Allow a factor two on those bounds. Each determinant has
    // absolute error <= 8 eps sum(side²). The local quadratic numerators,
    // division and sparse multiply cost at most 256 eps R² in operator norm
    // including both incident cells. Also allow for the final dot product.
    const auto R = patch.aspect;
    const auto gamma = eps * (256 * R * R + 8 * x.size() * R);
    const auto norm2 = dot(x, x);
    const auto qnorm = 2 * (std::sqrt(mismatch) + gamma * std::sqrt(norm2) +
                            16 * eps * std::sqrt(static_cast<long double>(x.size())) * lambda_max);

    // For any feasible x+d, write q=Mx-D^T lambda. Its energy differs from
    // x^T M x by 2 lambda^T(r-Dx) + 2 q^T d + d^T M d. Completing the square
    // bounds the last two terms below by -q^T M^-1 q. A tree correction of
    // the residual has each |d_e| <= ||r-Dx||_1 <= rho, giving an upper bound.
    const auto cost = dot(x, y);
    const auto margin = 2 * (gamma * norm2 + 2 * lambda_max * rho);
    const auto correction = std::sqrt(static_cast<long double>(patch.tree.size())) * rho;
    // Certify in the normalized units of x. Its physical squared norm can
    // lie outside the floating-point range even when every edge is normal.
    result.lower = cost - margin - 12 * R * qnorm * qnorm;
    result.upper = cost + margin + 2 * (qnorm + R * correction) * correction;
    result.cost = cost;
    if (!(result.lower > 0 && result.lower <= result.cost && result.cost <= result.upper &&
          result.upper - result.lower <= 1e-10L * result.cost && std::isfinite(result.upper)))
        throw std::invalid_argument("Whitney patch unresolved cost bounds");
    return result;
}

WhitneyPatch solve_component(const DefectMesh& mesh, std::span<const int> faces, std::span<const double> curl,
                             PatchBoundary boundary)
{
    double maximum = 0;
    for (double value : curl)
        maximum = std::max(maximum, std::abs(value));
    if (maximum == 0)
        return {};
    const auto patch = topology(mesh, faces, curl, boundary);
    const int exponent = std::ilogb(maximum);
    const auto scale = std::scalbn(1.L, exponent);
    Field rhs(curl.size() + 1);
    for (std::size_t f = 0; f < curl.size(); ++f)
        rhs[f] = curl[f] / scale;
    auto result = certify(patch, minimize(patch, rhs), curl, scale);
    result.cost_exponent = 2 * exponent;
    return result;
}

// Restore physical units only when all three shifts are exact. Compare
// against shifted limits so even testing the range cannot overflow.
WhitneyPatch physical_units(WhitneyPatch patch)
{
    using Limits = std::numeric_limits<long double>;
    const int exponent = patch.cost_exponent;
    if (std::abs(exponent) > Limits::max_exponent - Limits::min_exponent ||
        (exponent < 0 && patch.lower < std::scalbn(Limits::min(), -exponent)) ||
        (exponent > 0 && patch.upper > std::scalbn(Limits::max(), -exponent)))
        return patch;
    patch.lower = std::scalbn(patch.lower, exponent);
    patch.cost = std::scalbn(patch.cost, exponent);
    patch.upper = std::scalbn(patch.upper, exponent);
    patch.cost_exponent = 0;
    return patch;
}
} // namespace

WhitneyPatch whitney_patch(const DefectMesh& mesh, std::span<const int> faces, std::span<const double> curl,
                           PatchBoundary boundary)
{
    if (faces.empty() || faces.size() != curl.size() || faces.size() > mesh.faces().size() ||
        (boundary != PatchBoundary::Closed && boundary != PatchBoundary::Open))
        throw std::invalid_argument("Whitney patch needs selected faces, aligned circulations and a boundary mode");
    std::unordered_map<int, double> remaining;
    remaining.reserve(faces.size());
    for (std::size_t i = 0; i < faces.size(); ++i)
    {
        if (!std::isfinite(curl[i]))
            throw std::invalid_argument("Whitney patch needs finite circulations");
        if (faces[i] < 0 || static_cast<std::size_t>(faces[i]) >= mesh.faces().size() ||
            !remaining.emplace(faces[i], curl[i]).second)
            throw std::invalid_argument("Whitney patch needs distinct in-range face rows");
    }

    // Independent scales and stopping criteria keep a large component from
    // masking a small one. Two components may touch at a single vertex.
    WhitneyPatch total{};
    std::vector<int> component;
    std::vector<double> loads;
    component.reserve(faces.size());
    loads.reserve(faces.size());
    for (int seed : faces)
    {
        if (!remaining.contains(seed))
            continue;
        component.clear();
        loads.clear();
        const auto visit = [&](int f) {
            if (auto row = remaining.extract(f))
            {
                component.push_back(f);
                loads.push_back(row.mapped());
            }
        };
        visit(seed);
        std::size_t next = 0;
        while (next < component.size())
        {
            for (int adjacent : mesh.neighbors()[component[next++]])
            {
                if (adjacent >= 0)
                    visit(adjacent);
            }
        }
        if (component.size() == faces.size())
            return physical_units(solve_component(mesh, faces, curl, boundary));
        const auto part = solve_component(mesh, component, loads, boundary);
        if (part.cost == 0)
            continue;
        total.edges.insert(total.edges.end(), part.edges.begin(), part.edges.end());
        // Align to the larger load scale before adding. Even if the
        // smaller term rounds away, the outward step encloses its cost.
        const int exponent = total.cost == 0 ? part.cost_exponent : std::max(total.cost_exponent, part.cost_exponent);
        const auto sum = [&](long double a, long double b) {
            return std::scalbn(a, total.cost_exponent - exponent) + std::scalbn(b, part.cost_exponent - exponent);
        };
        total.cost = sum(total.cost, part.cost);
        total.lower = std::nextafter(sum(total.lower, part.lower), 0.L);
        total.upper = std::nextafter(sum(total.upper, part.upper), std::numeric_limits<long double>::infinity());
        total.cost_exponent = exponent;
    }
    if (!std::isfinite(total.upper))
        throw std::invalid_argument("Whitney patch unrepresentable component cost");
    std::ranges::sort(total.edges, [](WhitneyEdge a, WhitneyEdge b) { return a.edge < b.edge; });
    return physical_units(std::move(total));
}

} // namespace ATV::cpu::multiscale::internal
