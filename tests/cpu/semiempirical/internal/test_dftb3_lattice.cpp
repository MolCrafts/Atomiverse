#include "atomiverse/core/units.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_lattice.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
namespace se = ATV::cpu::semiempirical::internal;

struct Dftb3Lattice : testing::Test
{
    Mat3 cell = Mat3::diagonal(9., 10., 12.);
    se::Dftb3Lattice lattice{2};
    se::Dftb3Scc kernel{2};
    std::vector<double> x{1., 2.8}, y{2., 2.4}, z{3., 3.1}, q{.24, -.24};
    std::vector<double> u{se::element_3ob(8).hubbard_u, se::element_3ob(1).hubbard_u};
    std::vector<double> du{-.1575, -.1857};
    cpu::linalg::RealMatrix h, s;

    void SetUp() override
    {
        cell(0, 1) = 6.2;
        h.resize({5, 5});
        s.resize({5, 5});
    }
    void refresh(se::Dftb3Lattice& sum, std::optional<double> exponent)
    {
        h.fill(0.);
        s.fill(0.);
        sum.refresh(cpu::Box(cell), {8, 1}, {0, 4, 5}, u, du, x, y, z, h, s, kernel, exponent);
    }
    [[nodiscard]] double energy() const { return kernel.second_order_energy(q) + kernel.third_order_energy(q); }
};

TEST_F(Dftb3Lattice, RefreshPreservesSkewImagesAndDirectedShifts)
{
    refresh(lattice, 4.0);
    const double e = energy();
    const double overlap = s(0, 4);
    EXPECT_NE(kernel.gamma_charge_derivative(0, 1), kernel.gamma_charge_derivative(1, 0));
    std::vector<double> v(2);
    kernel.molecular_potential(q, v);
    constexpr double step = 1e-5;
    for (int i = 0; i < 2; ++i)
    {
        q[i] += step;
        const double plus = energy();
        q[i] -= 2 * step;
        EXPECT_NEAR((plus - energy()) / (2 * step), v[i], 1e-10);
        q[i] += step;
    }
    // Equivalent basis b -> b + 2a and an independent image of atom 1.
    cell(0, 1) += 2 * cell(0, 0);
    x[1] += cell(0, 1);
    y[1] += cell(1, 1);
    se::Dftb3Lattice other(2, 18.);
    refresh(other, 4.0);
    EXPECT_NEAR(energy(), e, 1e-11);
    EXPECT_NEAR(s(0, 4), overlap, 1e-12);
    EXPECT_NEAR(h(0, 4), h(4, 0), 1e-15);
}

TEST_F(Dftb3Lattice, RefreshCountsOnsiteAndNonzeroSelfImages)
{
    // Cubic point charge with uniform background, Madelung constant
    // (Hummer, Pratt and Garcia, J. Chem. Phys. 107, 9275).
    cell = Mat3::diagonal(32., 32., 32.);
    refresh(lattice, 4.0);
    EXPECT_NEAR(kernel.gamma(0, 0), u[0] - 2.837297479480619 / 32., 1e-12);
    EXPECT_DOUBLE_EQ(kernel.gamma_charge_derivative(0, 0), du[0] / 2);
    cell = Mat3::diagonal(8., 8., 8.);
    se::Dftb3Lattice small(2);
    refresh(small, 4.0);
    EXPECT_LT(kernel.gamma(0, 0), u[0] - 2.837297479480619 / 8.);
    EXPECT_NE(kernel.gamma_charge_derivative(0, 0), du[0] / 2);
    EXPECT_NE(s(0, 0), 0.);
}

TEST_F(Dftb3Lattice, AddForcesDifferentiatesBothChargeOrders)
{
    refresh(lattice, 4.0);
    AccReal fx[2]{};
    AccReal fy[2]{};
    AccReal fz[2]{};
    lattice.add_forces(q, fx, fy, fz);
    constexpr double step = 1e-5;
    for (auto [coord, f] : {std::pair{&x, fx}, std::pair{&y, fy}, std::pair{&z, fz}})
    {
        EXPECT_NEAR(f[0] + f[1], 0., 1e-11);
        (*coord)[0] += step;
        refresh(lattice, 4.0);
        const double plus = energy();
        (*coord)[0] -= 2 * step;
        refresh(lattice, 4.0);
        EXPECT_NEAR(f[0], (energy() - plus) * units::kHartreePerBohrInEvPerAngstrom / (2 * step), 1e-7);
        (*coord)[0] += step;
    }
}

TEST_F(Dftb3Lattice, RefreshChangesOnlyShortRangeImageForces)
{
    // Only the bond at R=2 Bohr lies inside the screening cutoff. Subtracting forces
    // cancels Ewald exactly. Slater integral derivatives as in DampedGamma.
    cell = Mat3::diagonal(40., 40., 40.);
    x[1] = x[0] + 2.;
    y[1] = y[0];
    z[1] = z[0];
    AccReal fx[2]{};
    AccReal fy[2]{};
    AccReal fz[2]{};
    refresh(lattice, std::nullopt);
    lattice.add_forces(q, fx, fy, fz);
    const double off = fx[0];
    fx[0] = fx[1] = 0;
    refresh(lattice, 3.5);
    EXPECT_DOUBLE_EQ(kernel.gamma_charge_derivative(1, 1), du[1] / 2);
    EXPECT_NEAR(kernel.gamma_charge_derivative(0, 1), du[0] * .255594370193879, 1e-12);
    EXPECT_NEAR(kernel.gamma_charge_derivative(1, 0), du[1] * .338248253937458, 1e-12);
    lattice.add_forces(q, fx, fy, fz);
    const double radial = -.082784359403656 + .069520309231247;
    const double oh = du[0] * (-.194888573466976 + .126284967890378);
    const double ho = du[1] * (-.262413966775679 + .186038102346951);
    EXPECT_NEAR(fx[0] - off,
                units::kHartreePerBohrInEvPerAngstrom * q[0] * q[1] * (radial + (q[0] * oh + q[1] * ho) / 3), 1e-11);
    EXPECT_NEAR(fx[0] + fx[1], 0., 1e-11);
}

TEST_F(Dftb3Lattice, RefreshRequiresRebuildForNewCell)
{
    refresh(lattice, 4.0);
    // Smaller face heights need more bonds, longer vectors more Ewald modes.
    for (double side : {6., 36.})
    {
        cell = Mat3::diagonal(side, side, side);
        EXPECT_THROW(refresh(lattice, 4.0), std::logic_error);
    }
}

TEST_F(Dftb3Lattice, RefreshRejectsOpenAxes)
{
    EXPECT_THROW(lattice.refresh(cpu::Box(Mat3::diagonal(9., 10., 11.), {true, false, true}), {8, 1}, {0, 4, 5}, u, du,
                                 x, y, z, h, s, kernel, 4.0),
                 std::invalid_argument);
}
} // namespace
