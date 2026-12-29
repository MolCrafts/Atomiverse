#include "atomiverse/cpu/finite_element/thin_shell.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace ATV::cpu::fem
{

ThinShell::ThinShell(double youngs_modulus, double poisson_ratio, double thickness)
    : youngs_modulus_(youngs_modulus), poisson_ratio_(poisson_ratio), thickness_(thickness)
{
    if (!(youngs_modulus > 0 && std::isfinite(youngs_modulus) && poisson_ratio > -1 && poisson_ratio < 0.5 &&
          thickness > 0 && std::isfinite(thickness)))
    {
        throw std::invalid_argument(
            "ThinShell needs positive finite Young's modulus and thickness and -1 < Poisson's ratio < 0.5");
    }
}

void ThinShell::add(std::span<const Vec3> gradient, double area, std::span<double> matrix) const
{
    constexpr std::size_t kSize = 3 * kUnknowns.size();
    if (gradient.size() != 3 || matrix.size() != kSize * kSize || !(area > 0 && std::isfinite(area)))
        throw std::invalid_argument("ThinShell needs a LinearTriangle of positive area and a 15 by 15 matrix");
    for (const Vec3& g : gradient)
    {
        if (g.z() != 0 || !std::isfinite(g.x()) || !std::isfinite(g.y()))
            throw std::invalid_argument("ThinShell needs a finite triangle parallel to the xy plane");
    }

    // The edge from i to j is perpendicular to the opposite barycentric gradient.
    const double det = gradient[1].cross(gradient[2]).z();
    if (det == 0 || !std::isfinite(det))
        throw std::invalid_argument("ThinShell needs independent barycentric gradients");
    std::array<Vec3, 3> edge;
    std::array<Vec3, 3> direction;
    std::array<Vec3, 6> strain;
    for (std::size_t i = 0; i < 3; ++i)
    {
        const Vec3& opposite = gradient[(i + 2) % 3];
        edge[i] = Vec3(opposite.y(), -opposite.x(), 0) / det;
        const double squared = edge[i].norm_squared();
        if (!(squared > 0 && std::isfinite(squared)))
            throw std::invalid_argument("ThinShell needs three finite edges of positive length");
        direction[i] = edge[i] * (6 / squared);
        strain[2 * i] = {gradient[i].x(), 0, gradient[i].y()};
        strain[2 * i + 1] = {0, gradient[i].y(), gradient[i].x()};
    }

    // Both blocks use the plane-stress law with engineering shear.
    // Integrating the odd term in z gives zero membrane/bending coupling.
    const double nu = poisson_ratio_;
    const double membrane = youngs_modulus_ * thickness_ / (1 - nu * nu);
    const double bending = membrane * thickness_ * thickness_ / 12;
    // Sum the equal-weight samples before scaling so cancelling terms share
    // one rounding of the material factor and each matrix entry is added once.
    const auto accumulate = [&]<std::size_t N>(const auto& samples, const std::array<int, N>& rows, double stiffness) {
        for (std::size_t i = 0; i < N; ++i)
        {
            std::array<double, N> row{};
            for (const auto& columns : samples)
            {
                const Vec3& b = columns[i];
                const Vec3 stress(b.x() + nu * b.y(), b.y() + nu * b.x(), (1 - nu) * b.z() / 2);
                for (std::size_t j = 0; j <= i; ++j)
                    row[j] += stress.dot(columns[j]);
            }
            for (std::size_t j = 0; j <= i; ++j)
            {
                const double entry = area * stiffness * (row[j] / samples.size());
                matrix[rows[i] * kSize + rows[j]] += entry;
                if (i != j)
                    matrix[rows[j] * kSize + rows[i]] += entry;
            }
        }
    };
    accumulate(std::array<decltype(strain), 1>{strain}, std::array{0, 1, 5, 6, 10, 11}, membrane);

    // Discrete Kirchhoff triangle (Batoz, Bathe & Ho, 1980, doi:10.1002/nme.1620151205).
    // Add 6 Li Lj e/|e|² times r = wj - wi - (βi + βj)·e/2 to the linear slope.
    // This enforces the cubic edge's tangential derivative at its midpoint
    // and leaves the normal slope linear. For quadratic w every r vanishes.
    // Curvatures are linear, so the three edge midpoints integrate their products exactly.
    std::array<std::array<Vec3, 9>, 3> midpoints{};
    for (std::size_t opposite = 0; opposite < midpoints.size(); ++opposite)
    {
        std::array<double, 3> l{0.5, 0.5, 0.5};
        l[opposite] = 0;
        auto& curvature = midpoints[opposite];
        for (std::size_t i = 0; i < 3; ++i)
        {
            curvature[3 * i + 1] = strain[2 * i];
            curvature[3 * i + 2] = strain[2 * i + 1];
        }
        for (std::size_t i = 0; i < 3; ++i)
        {
            const std::size_t j = (i + 1) % 3;
            const Vec3 g = gradient[j] * l[i] + gradient[i] * l[j];
            const Vec3& d = direction[i];
            const Vec3 correction(d.x() * g.x(), d.y() * g.y(), d.x() * g.y() + d.y() * g.x());
            curvature[3 * i] = curvature[3 * i] - correction;
            curvature[3 * j] = curvature[3 * j] + correction;
            for (int a = 0; a < 2; ++a)
            {
                const Vec3 slope = correction * (edge[i][a] / 2);
                for (std::size_t node : {i, j})
                    curvature[3 * node + 1 + a] = curvature[3 * node + 1 + a] - slope;
            }
        }
    }
    accumulate(midpoints, std::array{2, 3, 4, 7, 8, 9, 12, 13, 14}, bending);
}

} // namespace ATV::cpu::fem
