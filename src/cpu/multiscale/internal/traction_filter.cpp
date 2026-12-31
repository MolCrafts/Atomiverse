/// @file cpu/multiscale/internal/traction_filter.cpp
/// @brief Constrained Helmholtz filter for a fixed P1 surface.
#include "atomiverse/cpu/multiscale/internal/traction_filter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>

#include "surface_trace.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{
// Both positive definite blocks are small. Keep their lower factors for all
// sites and reject a lost direction relative to the largest diagonal.
void factor(std::span<long double> matrix, std::size_t n)
{
    long double scale = 0;
    for (std::size_t i = 0; i < n; ++i)
        scale = std::max(scale, matrix[i * n + i]);
    const long double threshold = 64 * n * std::numeric_limits<double>::epsilon() * scale;
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            long double value = matrix[i * n + j];
            for (std::size_t k = 0; k < j; ++k)
                value -= matrix[i * n + k] * matrix[j * n + k];
            if (!std::isfinite(value) || (i == j && !(value > threshold)))
                throw std::invalid_argument("unresolved traction filter factor");
            matrix[i * n + j] = i == j ? std::sqrt(value) : value / matrix[j * n + j];
        }
    }
}

void solve(std::span<const long double> lower, std::span<long double> rhs)
{
    const auto n = rhs.size();
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < i; ++j)
            rhs[i] -= lower[i * n + j] * rhs[j];
        rhs[i] /= lower[i * n + i];
    }
    for (std::size_t i = n; i-- > 0;)
    {
        for (std::size_t j = i + 1; j < n; ++j)
            rhs[i] -= lower[j * n + i] * rhs[j];
        rhs[i] /= lower[i * n + i];
    }
}

void assemble_filter(const TractionMesh& mesh, double length2, std::span<long double> mass,
                     std::span<long double> system)
{
    const auto n = mesh.nodes.size();
    // A common 90 degree rotation of the opposite edges cancels in the
    // gradient inner product. The mass is consistent in both D and B = M Q.
    for (const auto& face : mesh.faces)
    {
        if (face.size() != 3)
            throw std::invalid_argument("supply triangles for traction filtering");
        std::array<Vec3, 3> edge;
        for (int i = 0; i < 3; ++i)
            edge[i] = mesh.nodes[face[(i + 1) % 3]] - mesh.nodes[face[(i + 2) % 3]];
        const long double area = std::abs(edge[0].cross(edge[1]).z()) / 2;
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                const auto k = face[i] * n + face[j];
                mass[k] += area * (i == j ? 2 : 1) / 12;
                system[k] += length2 * edge[i].dot(edge[j]) / (4 * area);
            }
        }
    }
}

std::array<long double, 3> affine(const Vec3& p) { return {1, p.x(), p.y()}; }
} // namespace

std::vector<double> traction_weights(const TractionMesh& mesh)
{
    const auto n = mesh.nodes.size();
    const auto sites = mesh.points.size();
    const double length2 = mesh.length * mesh.length;
    if (!(mesh.length > 0) || !std::isnormal(length2))
        throw std::invalid_argument("supply a resolved positive traction length");
    if (n < 3 || sites == 0 || n > std::vector<long double>().max_size() / n ||
        sites > std::vector<double>().max_size() / n)
        throw std::invalid_argument("invalid traction filter dimensions");
    const bool spatial = !mesh.trace_nodes.empty() || !mesh.trace_points.empty();
    if (spatial && (mesh.trace_nodes.size() != n || mesh.trace_points.size() != sites))
        throw std::invalid_argument("inconsistent traction trace dimensions");
    const auto trace = ATV::cpu::internal::surface_trace(spatial ? mesh.trace_nodes : mesh.nodes, mesh.faces,
                                                         spatial ? mesh.trace_points : mesh.points);

    std::vector<long double> mass(n * n);
    std::vector<long double> system(n * n);
    assemble_filter(mesh, length2, mass, system);

    constexpr long double tolerance = 1e-10L;
    constexpr long double roundoff = 16 * std::numeric_limits<double>::epsilon();
    std::array<std::vector<long double>, 3> constraint;
    for (auto& column : constraint)
        column.resize(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        // Resolve the smoothing term and bound its assembly roundoff relative
        // to the local mass, which controls the constant mode.
        const auto diagonal = i * n + i;
        if (!(roundoff * mass[diagonal] < system[diagonal] && roundoff * system[diagonal] < tolerance * mass[diagonal]))
            throw std::invalid_argument("unresolved traction length relative to the mesh");
        for (std::size_t j = 0; j < n; ++j)
        {
            const auto k = i * n + j;
            system[k] += mass[k];
            const auto basis = affine(mesh.nodes[j]);
            for (int a = 0; a < 3; ++a)
                constraint[a][i] += mass[k] * basis[a];
        }
    }

    // D = M + length² S, C = M [1,x,y]. Eliminate the nodal unknowns
    // with W = D^-1 C and factor the three by three Schur complement C^T W.
    auto lower = system;
    factor(lower, n);
    auto response = constraint;
    for (auto& column : response)
        solve(lower, column);
    std::array<long double, 9> schur{};
    for (int a = 0; a < 3; ++a)
    {
        for (int b = 0; b < 3; ++b)
            schur[3 * a + b] = std::inner_product(constraint[a].begin(), constraint[a].end(), response[b].begin(), 0.L);
    }
    factor(schur, 3);

    std::vector<double> weights(n * sites);
    std::vector<long double> load(n);
    std::vector<long double> q(n);
    for (std::size_t s = 0; s < sites; ++s)
    {
        std::ranges::fill(load, 0);
        for (const auto& [node, value] : trace[s])
            load[node] = value;
        q = load;
        solve(lower, q);
        const auto target = affine(mesh.points[s]);
        std::array<long double, 3> lambda{};
        for (int a = 0; a < 3; ++a)
            lambda[a] = std::inner_product(constraint[a].begin(), constraint[a].end(), q.begin(), 0.L) - target[a];
        solve(schur, lambda);
        for (std::size_t i = 0; i < n; ++i)
        {
            for (int a = 0; a < 3; ++a)
                q[i] -= response[a][i] * lambda[a];
        }

        // Unit sites and patch diameter give a unit RHS scale. Verify the
        // nodal equations and moments of the actual signed double weights.
        std::array<long double, 3> moments{};
        for (std::size_t i = 0; i < n; ++i)
        {
            long double weight = 0;
            long double residual = -load[i];
            for (std::size_t j = 0; j < n; ++j)
            {
                weight += mass[i * n + j] * q[j];
                residual += system[i * n + j] * q[j];
            }
            const auto value = static_cast<double>(weight);
            weights[s * n + i] = value;
            const auto basis = affine(mesh.nodes[i]);
            for (int a = 0; a < 3; ++a)
            {
                residual += constraint[a][i] * lambda[a];
                moments[a] += value * basis[a];
            }
            if (!(std::abs(residual) <= tolerance))
                throw std::invalid_argument("unresolved traction filter residual");
        }
        for (int a = 0; a < 3; ++a)
        {
            if (!(std::abs(moments[a] - target[a]) <= tolerance))
                throw std::invalid_argument("unresolved traction filter moments");
        }
    }
    return weights;
}

} // namespace ATV::cpu::multiscale::internal
