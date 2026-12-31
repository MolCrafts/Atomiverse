/// @file cpu/multiscale/internal/j2_brick.cpp
/// @brief Integrate the endpoint stress and work on an undeformed cell.
#include "atomiverse/cpu/multiscale/internal/j2_brick.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>

#include "atomiverse/cpu/finite_element/element.h"

#include "compensated_sum.h"
#include "oriented_brick.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{
// Symmetric tensor indices in the material's ordinary shear convention.
constexpr int kIndex[3][3] = {{0, 3, 5}, {3, 1, 4}, {5, 4, 2}};

J2Tensor strain(const std::array<Vec3, 8>& u, const std::array<Vec3, 8>& gradient)
{
    J2Tensor result{};
    for (int i = 0; i < 3; ++i)
    {
        for (int j = i; j < 3; ++j)
        {
            CompensatedSum sum;
            for (int a = 1; a < 8; ++a)
            {
                // Subtract a translation before differentiation. Symmetrize before rounding either derivative.
                const long double du = static_cast<long double>(u[a][i]) - u[0][i];
                sum.add_product(du, (i == j ? 1.L : 0.5L) * gradient[a][j]);
                if (i != j)
                    sum.add_product(static_cast<long double>(u[a][j]) - u[0][j], 0.5L * gradient[a][i]);
            }
            result[kIndex[i][j]] = sum.value();
        }
    }
    return result;
}
} // namespace

J2Brick::J2Brick(const std::array<Vec3, 8>& position)
{
    std::array<Vec3, 8> local{};
    for (int a = 0; a < 8; ++a)
        local[a] = position[a] - position[0];
    const fem::LinearHexahedron hex;
    std::size_t q = 0;
    const auto record = [&](std::span<const Vec3> gradient, double volume) {
        if (q >= volume_.size() || !std::isnormal(volume))
            throw std::invalid_argument("Unresolved J2 quadrature volume");
        // A finite determinant alone cannot rule out a rounded-away cofactor.
        // Differentiating the coordinate field must reproduce the identity.
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                long double derivative = 0;
                for (int a = 0; a < 8; ++a)
                    derivative += static_cast<long double>(local[a][i]) * gradient[a][j];
                if (!(std::abs(derivative - (i == j ? 1 : 0)) <= 4096 * std::numeric_limits<double>::epsilon()))
                    throw std::invalid_argument("Unresolved J2 gradients");
            }
        }
        std::ranges::copy(gradient, gradient_[q].begin());
        volume_[q++] = volume;
    };
    if (!oriented_brick(local) || !fem::integrate(hex, local, record) || q != volume_.size())
        throw std::invalid_argument("Invalid J2 brick geometry");
}

J2Cell J2Brick::trial(const J2Increment& material, const std::array<Vec3, 8>& before, const std::array<Vec3, 8>& after,
                      const std::array<J2History, 8>& accepted, double weight) const
{
    if (!(weight >= 0 && weight <= 1))
        throw std::invalid_argument("Expected a J2 cell weight in [0, 1]");
    J2Cell result{};
    for (int q = 0; q < 8; ++q)
        result.points[q] = material.trial(strain(before, gradient_[q]), strain(after, gradient_[q]), accepted[q]);
    if (weight == 0)
    {
        result.force.fill(Vec3::zeros());
        return result;
    }

    // The force exerted by the cell is minus the gradient of incremental potential.
    for (int a = 0; a < 8; ++a)
    {
        for (int i = 0; i < 3; ++i)
        {
            CompensatedSum force;
            for (int q = 0; q < 8; ++q)
            {
                CompensatedSum traction;
                for (int j = 0; j < 3; ++j)
                    traction.add_product(result.points[q].stress[kIndex[i][j]], gradient_[q][a][j]);
                force.add(traction, -static_cast<long double>(weight) * volume_[q]);
            }
            result.force[a][i] = force.value();
        }
    }

    for (const auto term : {&J2Energy::elastic, &J2Energy::hardening, &J2Energy::yield_loss,
                            &J2Energy::elastic_remainder, &J2Energy::hardening_remainder, &J2Energy::work})
    {
        CompensatedSum energy;
        for (int q = 0; q < 8; ++q)
            energy.add_product(result.points[q].energy.*term, static_cast<long double>(weight) * volume_[q]);
        result.energy.*term = energy.value();
    }
    return result;
}

} // namespace ATV::cpu::multiscale::internal
