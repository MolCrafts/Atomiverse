#include <complex>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/g0w0.h"
#include "atomiverse/cpu/scf/internal/contour_screening.h"
#include "atomiverse/cpu/scf/rhf.h"

namespace
{
using namespace ATV::cpu::scf;

TEST(G0W0, SetContourUpdatesGridAndBroadeningTogether)
{
    const RHF rhf{BasisSet::STO3G};
    G0W0 gw{rhf};
    EXPECT_EQ(gw.nw(), 100);
    EXPECT_DOUBLE_EQ(gw.eta_ha(), 0.001);
    gw.set_contour(64, 0.002);
    EXPECT_EQ(gw.nw(), 64);
    EXPECT_DOUBLE_EQ(gw.eta_ha(), 0.002);
}

TEST(G0W0, SolveCdRejectsPeriodicReference)
{
    RHF rhf{BasisSet::STO3G};
    rhf.set_periodic(true);
    EXPECT_THROW(static_cast<void>(G0W0{rhf}.solve_cd({0})), std::invalid_argument);
}

TEST(G0W0, SolveCdRejectsMissingReference)
{
    const RHF rhf{BasisSet::STO3G};
    EXPECT_THROW(static_cast<void>(G0W0{rhf}.solve_cd({0})), std::runtime_error);
}

TEST(G0W0, SolveCdRejectsLinearization)
{
    const RHF rhf{BasisSet::STO3G};
    const G0W0 linear{rhf, true};
    EXPECT_THROW(static_cast<void>(linear.solve_cd({0})), std::invalid_argument);
}

// X=(1,2)ᵀ, b=(3,-1)ᵀ, so Xᵀb=1 and XᵀX=5. Sherman–Morrison gives
// bᵀ[(I-rXXᵀ)⁻¹-I]b = r/(1-5r). With two parallel transitions the
// response is their sum. This exercises both sides of the dimension choice.
TEST(ContourScreening, ImaginaryContractsScreenedPairs)
{
    const internal::ContourScreening reduced({{1.}, {2.}}, {{3.}, {-1.}}, {2.});
    const internal::ContourScreening direct({{1., 1.}, {2., 2.}}, {{3.}, {-1.}}, {2., 3.});
    std::vector<double> w(1);
    reduced.imaginary(1, w);
    constexpr double r = -8. / 5;
    EXPECT_NEAR(w[0], r / (1 - 5 * r), 1e-13);
    direct.imaginary(1, w);
    constexpr double total = r - 12. / 10;
    EXPECT_NEAR(w[0], total / (1 - 5 * total), 1e-13);
}

TEST(ContourScreening, ResidueIncludesOnlyResonantBroadeningAndContourSign)
{
    using Complex = std::complex<double>;
    internal::ContourScreening reduced({{1.}, {2.}}, {{3.}, {-1.}}, {2.});
    internal::ContourScreening direct({{1., 1.}, {2., 2.}}, {{3.}, {-1.}}, {2., 3.});
    // u=1, 2η=1. For d=2 the resonant term is -1-i and the other is -2/3.
    const Complex r(-1. - 2. / 3, -1.);
    const Complex total = r + Complex(-4. / 5 - 0.5, -2. / 5);
    EXPECT_LT(std::abs(reduced.residue(0, 2, 0, 1, 0.5) - r / (1. - 5. * r)), 1e-13);
    EXPECT_LT(std::abs(direct.residue(0, -2, 0, -1, 0.5) + total / (1. - 5. * total)), 1e-13);
}

TEST(ContourScreening, ResidueShiftsCoupledTransitionsAndRefactorsForNewBroadening)
{
    using Complex = std::complex<double>;
    // Two parallel transitions with different gaps, now in transition space.
    // Sherman–Morrison gives the same scalar contraction as above.
    internal::ContourScreening w({{1., 1.}, {2., 2.}, {0., 0.}}, {{3.}, {-1.}, {0.}}, {2., 3.});
    for (double eta : {0.5, 0.01})
    {
        for (double u : {1., 2., 3.})
        {
            const Complex r = 2. / Complex(u - 2, 2 * eta) - 2. / (u + 2) + 2. / Complex(u - 3, 2 * eta) - 2. / (u + 3);
            EXPECT_LT(std::abs(w.residue(0, u + 1, 0, 1, eta) - r / (1. - 5. * r)), 1e-13);
        }
    }
}

TEST(ContourScreening, ResidueExcludesEndpointsAndExterior)
{
    internal::ContourScreening w({{1.}, {2.}}, {{3.}, {-1.}}, {2.});
    for (double pole : {-1., 0., 2., 3.})
        EXPECT_EQ(w.residue(0, 2, 0, pole, 0.5), std::complex<double>{});
}
} // namespace
