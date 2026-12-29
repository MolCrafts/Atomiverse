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
    const auto integrate_block = [&]<std::size_t N, std::size_t P>(const std::array<std::array<Vec3, N>, P>& samples,
                                                                   double stiffness) {
        std::array<std::array<double, N>, N> block{};
        for (std::size_t i = 0; i < N; ++i)
        {
            for (const auto& columns : samples)
            {
                const Vec3& b = columns[i];
                const Vec3 stress(b.x() + nu * b.y(), b.y() + nu * b.x(), (1 - nu) * b.z() / 2);
                for (std::size_t j = 0; j <= i; ++j)
                    block[i][j] += stress.dot(columns[j]);
            }
            for (std::size_t j = 0; j <= i; ++j)
                block[i][j] = area * stiffness * (block[i][j] / P);
        }
        return block;
    };
    const auto accumulate = [&](const auto& block, const auto& rows) {
        for (std::size_t i = 0; i < rows.size(); ++i)
        {
            for (std::size_t j = 0; j <= i; ++j)
            {
                matrix[rows[i] * kSize + rows[j]] += block[i][j];
                if (i != j)
                    matrix[rows[j] * kSize + rows[i]] += block[i][j];
            }
        }
    };
    accumulate(integrate_block(std::array<decltype(strain), 1>{strain}, membrane), std::array{0, 1, 5, 6, 10, 11});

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
    auto block = integrate_block(midpoints, bending);
    // A uniform transverse shift does no work, so Kww has zero row sums.
    // Independent rounding leaves small spurious forces that grow as the
    // mesh is refined (Kww scales as D / length²). Round the three edge
    // coefficients to a common binary spacing at the sum of absolute entries.
    // Then Kii = -sum(Kij, j != i) is exact, with at most one spacing of
    // rounding error from the two edges. Only the lower triangle is stored.
    double scale = 0;
    for (std::size_t i = 0; i < block.size(); i += 3)
    {
        scale += block[i][i];
        for (std::size_t j = 0; j < i; j += 3)
            scale += 2 * std::abs(block[i][j]);
    }
    if (scale > 0 && std::isfinite(scale))
    {
        const double spacing = scale - std::nextafter(scale, 0.0);
        for (std::size_t i = 0; i < block.size(); i += 3)
        {
            block[i][i] = 0;
            for (std::size_t j = 0; j < i; j += 3)
            {
                block[i][j] = spacing * std::round(block[i][j] / spacing);
                block[i][i] -= block[i][j];
                block[j][j] -= block[i][j];
            }
        }
    }
    accumulate(block, std::array{2, 3, 4, 7, 8, 9, 12, 13, 14});
}

} // namespace ATV::cpu::fem
