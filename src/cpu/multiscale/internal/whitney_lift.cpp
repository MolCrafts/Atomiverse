/// @file cpu/multiscale/internal/whitney_lift.cpp
/// @brief Face-tree lift and projection off the interior P1 gradients.
#include "atomiverse/cpu/multiscale/internal/whitney_lift.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <ranges>
#include <stdexcept>

#include "compensated_sum.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{
using Gradient = std::array<long double, 2>;

long double dot(const Gradient& a, const Gradient& b) { return a[0] * b[0] + a[1] * b[1]; }

// sqrt(area) grad(lambda_i) is invariant under a common change of length unit.
std::array<Gradient, 3> gradients(const std::array<double, 2>& p, const std::array<double, 2>& q,
                                  const std::array<double, 2>& r)
{
    std::array<Gradient, 3> v{{{p[0], p[1]}, {q[0], q[1]}, {r[0], r[1]}}};
    long double scale = 0;
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 2; ++j)
            scale = std::max(scale, std::abs(v[i][j] - v[(i + 1) % 3][j]));
    }
    int exponent = 0;
    std::frexp(scale, &exponent);
    for (auto& point : v)
    {
        for (auto& coordinate : point)
            coordinate = std::scalbn(coordinate, -exponent);
    }

    // Sum the six signed products of the scaled coordinates directly.
    // Rounding the edge differences first can spoil the area of a thin face.
    CompensatedSum area;
    for (int i = 0; i < 3; ++i)
    {
        const auto& a = v[i];
        const auto& b = v[(i + 1) % 3];
        area.add_product(a[0], b[1]);
        area.add_product(-a[1], b[0]);
    }
    // value() returns double. Recover the remainder before computing the
    // gradients, whose contributions can nearly cancel at an interior node.
    const double high = area.value();
    area.add(-high);
    const long double det = static_cast<long double>(high) + area.value();
    if (!(det > 0) || !std::isfinite(det))
        throw std::invalid_argument("WhitneyLift needs resolved triangles");
    const auto d = std::sqrt(2 * det);
    std::array<Gradient, 3> g;
    for (int i = 0; i < 3; ++i)
    {
        const auto& a = v[(i + 1) % 3];
        const auto& b = v[(i + 2) % 3];
        g[i] = {(a[1] - b[1]) / d, (b[0] - a[0]) / d};
    }
    return g;
}

int orientation(const std::array<int, 3>& node, int i) { return node[i] < node[(i + 1) % 3] ? 1 : -1; }

constexpr long double curl_tolerance = 1e-12L;
} // namespace

WhitneyLift::WhitneyLift(const DefectMesh& mesh)
    : edges_(mesh.edges().begin(), mesh.edges().end()), equations_(mesh.points().size()), subtree_(mesh.faces().size()),
      field_(edges_.size()), result_(edges_.size())
{
    const auto faces = mesh.faces();
    const auto points = mesh.points();
    if (faces.empty())
        throw std::invalid_argument("WhitneyLift needs a nonempty disk");

    // A child traverses its parent edge in the opposite direction to the parent.
    std::vector<bool> seen(faces.size());
    std::vector<bool> boundary(points.size());
    std::vector<int> order{0};
    seen[0] = true;
    tree_.reserve(faces.size() - 1);
    for (std::size_t k = 0; k < order.size(); ++k)
    {
        const int f = order[k];
        for (int i = 0; i < 3; ++i)
        {
            const int child = mesh.neighbors()[f][i];
            if (child < 0)
            {
                boundary[faces[f][i]] = boundary[faces[f][(i + 1) % 3]] = true;
            }
            else if (!seen[child])
            {
                seen[child] = true;
                order.push_back(child);
                tree_.push_back({child, f, mesh.face_edges()[f][i], -orientation(faces[f], i)});
            }
        }
    }

    // G^T M G is exactly the scalar P1 stiffness. Store one coefficient per
    // interior pair and omit the Dirichlet rows and columns from the iteration.
    std::vector<long double> off_diagonal(edges_.size());
    cells_.reserve(faces.size());
    for (std::size_t f = 0; f < faces.size(); ++f)
    {
        const auto& v = faces[f];
        const auto& e = mesh.face_edges()[f];
        const auto g = gradients(points[v[0]], points[v[1]], points[v[2]]);
        long double trace = 0;
        for (int i = 0; i < 3; ++i)
        {
            const auto diagonal = dot(g[i], g[i]);
            equations_[v[i]].diagonal += diagonal;
            off_diagonal[e[i]] += dot(g[i], g[(i + 1) % 3]);
            trace += diagonal;
        }
        cells_.push_back({v, e, g, trace / 36});
    }
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        if (!boundary[i])
            interior_.push_back(static_cast<int>(i));
    }
    for (std::size_t e = 0; e < edges_.size(); ++e)
    {
        const auto [i, j] = edges_[e];
        if (!boundary[i] && !boundary[j])
            couplings_.push_back({i, j, off_diagonal[e]});
    }
}

// On each triangle the Whitney field is a constant plus a rigid rotation
// about the centroid. Only the constant contributes to G^T M x. The rotation
// has angular speed circulation/(2A), and integral |x-c|² = A sum(edge²)/36.
long double WhitneyLift::assemble(std::span<const double> curl, long double scale)
{
    for (auto& eq : equations_)
        eq.residual = 0;
    long double energy = 0;
    for (std::size_t f = 0; f < cells_.size(); ++f)
    {
        const auto& cell = cells_[f];
        const auto& g = cell.gradient;
        Gradient mean{};
        long double circulation = 0;
        for (int i = 0; i < 3; ++i)
        {
            const auto a = orientation(cell.node, i) * field_[cell.edge[i]];
            circulation += a;
            for (int j = 0; j < 2; ++j)
                mean[j] += a * (g[(i + 1) % 3][j] - g[i][j]) / 3;
        }
        if (!(std::abs(circulation - curl[f] / scale) <= curl_tolerance))
            throw std::invalid_argument("WhitneyLift could not resolve the face circulations");
        energy += dot(mean, mean) + cell.rotation * circulation * circulation;
        for (int i = 0; i < 3; ++i)
            equations_[cell.node[i]].residual += dot(g[i], mean);
    }
    return energy;
}

void WhitneyLift::project()
{
    // Jacobi PCG on the interior block, starting from a zero potential.
    // The recurrence is only a stopping hint. Check G^T M x on the rounded result below.
    for (int i : interior_)
    {
        auto& eq = equations_[i];
        eq.potential = eq.direction = 0;
    }
    long double previous = 0;
    for (std::size_t step = 0; step <= 2 * interior_.size() + 32; ++step)
    {
        long double rho = 0;
        long double norm = 0;
        for (int i : interior_)
        {
            const auto& eq = equations_[i];
            rho += eq.residual * eq.residual / eq.diagonal;
            norm = std::max(norm, std::abs(eq.residual));
        }
        if (!std::isfinite(rho))
            throw std::invalid_argument("WhitneyLift nonfinite projection residual");
        if (norm <= 1e-14L)
            return;
        const long double beta = step == 0 ? 0 : rho / previous;
        for (int i : interior_)
        {
            auto& eq = equations_[i];
            eq.direction = eq.residual / eq.diagonal + beta * eq.direction;
            eq.product = eq.diagonal * eq.direction;
        }
        for (const auto& [i, j, value] : couplings_)
        {
            equations_[i].product += value * equations_[j].direction;
            equations_[j].product += value * equations_[i].direction;
        }
        long double curvature = 0;
        for (int i : interior_)
            curvature += equations_[i].direction * equations_[i].product;
        if (!(curvature > 0) || !std::isfinite(curvature))
            throw std::invalid_argument("WhitneyLift unresolved projection curvature");
        const auto alpha = rho / curvature;
        for (int i : interior_)
        {
            auto& eq = equations_[i];
            eq.potential += alpha * eq.direction;
            eq.residual -= alpha * eq.product;
        }
        previous = rho;
    }
    throw std::invalid_argument("WhitneyLift projection did not converge");
}

double WhitneyLift::solve(std::span<const double> curl, std::span<double> edges)
{
    if (curl.size() != cells_.size() || edges.size() != edges_.size())
        throw std::invalid_argument("WhitneyLift needs one circulation per face and one output per edge");
    long double scale = 0;
    CompensatedSum net;
    for (double value : curl)
    {
        if (!std::isfinite(value))
            throw std::invalid_argument("WhitneyLift needs finite circulations");
        net.add(value);
        scale = std::max(scale, std::abs(static_cast<long double>(value)));
    }
    if (scale == 0)
    {
        std::ranges::fill(edges, 0);
        return 0;
    }

    // Test the original periods before normalization. Large opposing loads
    // must not hide a net period, nor may a tiny one-sided load pass.
    if (std::abs(net.value()) > curl_tolerance * std::min(scale, 1.L))
        throw std::invalid_argument("WhitneyLift requires zero net circulation");

    std::ranges::fill(field_, 0);
    for (std::size_t f = 0; f < curl.size(); ++f)
        subtree_[f] = curl[f] / scale;
    for (const auto& arc : std::views::reverse(tree_))
    {
        field_[arc.edge] = arc.sign * subtree_[arc.child];
        subtree_[arc.parent] += subtree_[arc.child];
    }
    if (!(std::abs(subtree_[0]) <= curl_tolerance))
        throw std::invalid_argument("WhitneyLift requires zero net circulation");
    if (!interior_.empty())
    {
        assemble(curl, scale);
        project();
    }

    // Subtract G z. Boundary vertices have identically zero potential.
    for (std::size_t e = 0; e < edges_.size(); ++e)
    {
        const auto [i, j] = edges_[e];
        const auto value = (field_[e] - (equations_[j].potential - equations_[i].potential)) * scale;
        if (!(std::abs(value) <= std::numeric_limits<double>::max()))
            throw std::invalid_argument("WhitneyLift unrepresentable edge integral");
        result_[e] = static_cast<double>(value);
        field_[e] = result_[e] / scale;
    }
    // Check the actual double output in Burgers periods. A large circulation
    // elsewhere must not mask a small face lost when its edges were rounded.
    for (std::size_t f = 0; f < cells_.size(); ++f)
    {
        const auto& cell = cells_[f];
        CompensatedSum error;
        error.add(-curl[f]);
        for (int i = 0; i < 3; ++i)
            error.add(orientation(cell.node, i) * result_[cell.edge[i]]);
        const auto local = std::max(1.L, std::abs(static_cast<long double>(curl[f])));
        if (std::abs(error.value()) > curl_tolerance * std::min(scale, local))
            throw std::invalid_argument("WhitneyLift could not represent the local circulation");
    }
    const auto energy = assemble(curl, scale) * scale * scale;
    for (int i : interior_)
    {
        if (!(std::abs(equations_[i].residual) <= 1e-11L))
            throw std::invalid_argument("WhitneyLift unresolved gradient projection");
    }
    if (!(energy >= std::numeric_limits<double>::min() && energy <= std::numeric_limits<double>::max()))
        throw std::invalid_argument("WhitneyLift unresolved squared norm");
    std::ranges::copy(result_, edges.begin());
    return static_cast<double>(energy);
}

} // namespace ATV::cpu::multiscale::internal
