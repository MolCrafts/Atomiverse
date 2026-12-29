/// @file tests/cpu/gpw/internal/test_gamma_matrices.cpp
/// @brief Analytic local forces at Γ.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <numbers>
#include <vector>

#include "atomiverse/cpu/gpw/internal/gamma_matrices.h"
#include "atomiverse/cpu/gpw/internal/gpw_forces.h"

TEST(GammaMatrices, AddLocalGammaForcesUsesNearestImageAndOppositeSigns)
{
    using namespace ATV::cpu::gpw;
    internal::GpwAtom orbital;
    orbital.basis = {{{0.5}}};
    internal::GpwAtom center;
    center.pos[0] = 19.0;
    center.rloc = 0.5;
    center.cloc = {1.0};
    const internal::GpwGeometry geometry({orbital, center}, {20., 20., 20.}, 10., 1e-12, true,
                                         internal::GpwGridTables::none);
    std::array<std::array<GridBasisFunction, 3>, 1> derivatives;
    std::array<std::array<double, 3>, 1> radii{};
    for (int d = 0; d < 3; ++d)
    {
        derivatives[0][d] = internal::deriv_bf(orbital.basis[0], d);
        radii[0][d] = basis_function_radius(derivatives[0][d], 1e-12);
    }
    const std::array owner{0};
    const ATV::cpu::linalg::RealMatrix density = {{1.0}};
    std::vector<std::array<double, 3>> force(2);
    internal::add_local_gamma_forces(geometry, derivatives, radii, owner, geometry.ao.mimg, density, force);

    // Gaussian product theorem for exp(-|r-A|²) exp(-2|r-C|²) with A-C = +1 along x.
    // E = (π/3)^(3/2) exp(-2|A-C|²/3), so -∂E/∂A_x = 4E/3.
    const double expected = (4.0 / 3.0) * std::pow(std::numbers::pi / 3.0, 1.5) * std::exp(-2.0 / 3.0);
    EXPECT_NEAR(force[0][0], expected, 1e-13);
    EXPECT_NEAR(force[1][0], -expected, 1e-13);
    for (const auto& f : force)
    {
        EXPECT_EQ(f[1], 0.0);
        EXPECT_EQ(f[2], 0.0);
    }
}
