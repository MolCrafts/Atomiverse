#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"

#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/unrestricted_casida.h"

namespace
{
using namespace ATV::cpu::scf;
using internal::UnrestrictedCasida;
constexpr auto hf = UnrestrictedCasida::Kernel::HartreeFock;

TEST(UnrestrictedCasida, ConstructorCouplesUnequalSpinSpacesAndPermutesExchange)
{
    const RealMatrix c = xt::eye<double>(4);
    const RealVector e = {0., 1., 3., 5.};
    SlaterDeterminant det(c, e, {1., 1., 0., 0.}, 2, c, e, {1., 0., 0., 0.}, 1);
    internal::IntegralWorkspace pack;
    pack.ERI = xt::zeros<double>({4, 4, 4, 4});
    pack.ERI(1, 3, 0, 2) = 0.2;
    pack.ERI(1, 0, 3, 2) = 0.7;
    pack.ERI(1, 3, 0, 1) = 0.4;
    UnrestrictedCasida w(det, pack, 7, hf);
    EXPECT_DOUBLE_EQ(w.A(3, 0), -0.5);
    EXPECT_DOUBLE_EQ(w.A(0, 3), -0.5);
    EXPECT_DOUBLE_EQ(w.A(3, 4), 0.4);
    EXPECT_DOUBLE_EQ(w.A(4, 3), 0.4);
    EXPECT_DOUBLE_EQ(w.A(4, 4), 1.);
}

TEST(UnrestrictedCasida, ConstructorContractsRotatedNoncontiguousOrbitals)
{
    const RealMatrix ca = {{0.6, -0.8, 0., 0.}, {0.8, 0.6, 0., 0.}, {0., 0., 1., 0.}, {0., 0., 0., 1.}};
    const RealMatrix cb = {{1., 0., 0., 0.}, {0., 0.8, -0.6, 0.}, {0., 0.6, 0.8, 0.}, {0., 0., 0., 1.}};
    const RealVector e = {0., 2., 1., 3.};
    SlaterDeterminant det(ca, e, {1., 0., 1., 0.}, 2, cb, e, {1., 0., 0., 0.}, 1);
    internal::IntegralWorkspace pack;
    pack.ERI = xt::zeros<double>({4, 4, 4, 4});
    pack.ERI(2, 3, 0, 1) = 2.;
    pack.ERI(2, 0, 3, 1) = 5.;
    // Alpha 2->3 couples to 0->1 with two factors of 0.6 for alpha
    // and one factor of 0.8 for beta. Only equal spins exchange.
    const UnrestrictedCasida j(det, pack, 7, UnrestrictedCasida::Kernel::Coulomb);
    const UnrestrictedCasida jk(det, pack, 7, hf);
    EXPECT_NEAR(j.A(3, 0), 2. * 0.36, 1e-14);
    EXPECT_NEAR(jk.A(3, 0), (2. - 5.) * 0.36, 1e-14);
    EXPECT_DOUBLE_EQ(j.A(3, 4), 1.6);
    EXPECT_DOUBLE_EQ(jk.A(3, 4), 1.6);
    EXPECT_DOUBLE_EQ(jk.A(5, 3), -1.2);
}

TEST(UnrestrictedCasida, ConstructorProjectsMixedBlockAndNoncontiguousCore)
{
    const RealMatrix c = xt::eye<double>(4);
    SlaterDeterminant det(c, {-1., 1., -2., 2.}, {1., 0., 1., 0.}, 2, c, {0., 1., 2., 3.}, {1., 0., 0., 0.}, 1);
    internal::IntegralWorkspace pack;
    pack.ERI = xt::zeros<double>({4, 4, 4, 4});
    // With identity MOs each element reads a single chemist integral.
    pack.ERI(2, 3, 0, 1) = 0.25;
    pack.ERI(2, 1, 2, 1) = 0.5;
    const UnrestrictedCasida w(det, pack, 5, UnrestrictedCasida::Kernel::Coulomb, 1);
    EXPECT_EQ(w.na, 2);
    EXPECT_EQ(w.nb, 3);
    EXPECT_EQ(w.de, (std::vector<double>{3., 4., 1., 2., 3.}));
    EXPECT_DOUBLE_EQ(w.A(0, 0), 3.5);
    EXPECT_DOUBLE_EQ(w.A(1, 2), 0.25);
    EXPECT_DOUBLE_EQ(w.A(2, 1), 0.25);
}

TEST(UnrestrictedCasida, ConstructorAllowsEitherEmptySpinButRejectsEmptyUnion)
{
    const RealMatrix c = xt::eye<double>(3);
    const RealVector f = {1., 0., 0.};
    SlaterDeterminant det(c, {0., 1., 2.}, f, 1, c, {0., 3., 4.}, f, 1);
    internal::IntegralWorkspace pack;
    pack.ERI = xt::zeros<double>({3, 3, 3, 3});
    constexpr auto j = UnrestrictedCasida::Kernel::Coulomb;
    const double ev = ATV::units::kHartreeInEv;
    const UnrestrictedCasida a(det, pack, 1, j, std::array{ev, ev});
    EXPECT_EQ(a.nb, 0);
    EXPECT_DOUBLE_EQ(a.A(0, 0), 1.);
    const UnrestrictedCasida b(det, pack, 1, j, std::array{4 * ev, 4 * ev});
    EXPECT_EQ(b.na, 0);
    EXPECT_DOUBLE_EQ(b.A(0, 0), 4.);
    EXPECT_THROW(UnrestrictedCasida(det, pack, 1, j, std::array{0., 1.}), std::invalid_argument);
    EXPECT_THROW(UnrestrictedCasida(det, pack, 2, j, std::array{ev, ev}), std::invalid_argument);
}

TEST(UnrestrictedCasida, ConstructorLimitsSelectedPairsAndContractsSparseDiagonal)
{
    // 2 * 17 * 17 = 578 raw pairs. Integer energies make precisely
    // the 17 diagonal gaps in each spin equal to 17 Ha.
    const RealMatrix c = xt::eye<double>(34);
    const RealVector e = xt::arange<double>(34);
    RealVector f = xt::zeros<double>({34});
    std::fill_n(f.data(), 17, 1.);
    SlaterDeterminant det(c, e, f, 17, c, e, f, 17);
    internal::IntegralWorkspace pack;
    constexpr auto j = UnrestrictedCasida::Kernel::Coulomb;
    EXPECT_THROW(UnrestrictedCasida(det, pack, 1, j, std::array{0., 1000.}), std::runtime_error);
    pack.ERI = xt::zeros<double>({34, 34, 34, 34});
    pack.ERI(0, 17, 16, 33) = pack.ERI(16, 33, 0, 17) = .125;
    const double gap = 17 * ATV::units::kHartreeInEv;
    const UnrestrictedCasida w(det, pack, 34, j, std::array{gap, gap});
    EXPECT_EQ(w.nov, 34);
    EXPECT_DOUBLE_EQ(w.A(0, 33), .125);
    EXPECT_DOUBLE_EQ(w.A(16, 17), .125);
    EXPECT_DOUBLE_EQ(w.A(10, 10), 17.);
}

TEST(UnrestrictedCasida, ConstructorRejectsFractionalOccupations)
{
    const RealMatrix c = xt::eye<double>(2);
    SlaterDeterminant det(c, {0., 1.}, {0.5, 0.5}, 1, c, {0., 1.}, {0., 0.}, 0);
    internal::IntegralWorkspace pack;
    EXPECT_THROW(UnrestrictedCasida(det, pack, 1, hf), std::invalid_argument);
}

TEST(UnrestrictedCasida, ConstructorChecksCapacityBeforeBuildingIntegrals)
{
    const RealMatrix c = xt::eye<double>(46);
    RealVector f = xt::zeros<double>({46});
    for (int i = 0; i < 23; ++i)
        f(i) = 1.;
    const RealVector zero = xt::zeros<double>({46});
    SlaterDeterminant det(c, zero, f, 23, c, zero, zero, 0);
    internal::IntegralWorkspace pack;
    EXPECT_THROW(UnrestrictedCasida(det, pack, 1, hf), std::runtime_error);
}

TEST(UnrestrictedCasida, TdaSelectsNormalizedPositiveRootsWithEmptyBeta)
{
    const RealMatrix c = xt::eye<double>(3);
    const RealVector e = {0., 0.001, 2.};
    SlaterDeterminant det(c, e, {1., 0., 0.}, 1, c, e, {0., 0., 0.}, 0);
    internal::IntegralWorkspace pack;
    pack.ERI = xt::zeros<double>({3, 3, 3, 3});
    const auto roots = UnrestrictedCasida(det, pack, 1, hf).tda();
    EXPECT_DOUBLE_EQ(roots.omega(0), 2.);
    EXPECT_DOUBLE_EQ(std::abs(roots.X(0, 1)), 1.);
    EXPECT_THROW(static_cast<void>(UnrestrictedCasida(det, pack, 2, hf).tda()), std::runtime_error);
}

TEST(UnrestrictedCasida, TransitionDipolesSumSpinsCoherently)
{
    internal::TDHFPack::Roots roots;
    const double a = std::sqrt(0.5);
    roots.X = {{a, a}, {a, -a}};
    roots.Y = xt::zeros<double>({2, 2});
    auto d = UnrestrictedCasida::transition_dipoles(roots, {{1., 0., 0.}, {1., 0., 0.}});
    EXPECT_NEAR(d(0, 0), 2 * a, 1e-14);
    EXPECT_NEAR(d(1, 0), 0., 1e-14);
}
} // namespace
