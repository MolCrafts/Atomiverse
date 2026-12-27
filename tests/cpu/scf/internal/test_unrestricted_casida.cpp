#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/unrestricted_casida.h"

namespace {
using namespace ATV::cpu::scf;
using internal::UnrestrictedCasida;
constexpr auto hf = UnrestrictedCasida::Kernel::HartreeFock;

TEST(UnrestrictedCasida,
     ConstructorCouplesUnequalSpinSpacesAndPermutesExchange) {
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

TEST(UnrestrictedCasida, ConstructorContractsRotatedNoncontiguousOrbitals) {
    const RealMatrix ca = {{0.6, -0.8, 0., 0.},
                           {0.8, 0.6, 0., 0.},
                           {0., 0., 1., 0.},
                           {0., 0., 0., 1.}};
    const RealMatrix cb = {{1., 0., 0., 0.},
                           {0., 0.8, -0.6, 0.},
                           {0., 0.6, 0.8, 0.},
                           {0., 0., 0., 1.}};
    const RealVector e = {0., 2., 1., 3.};
    SlaterDeterminant det(ca, e, {1., 0., 1., 0.}, 2, cb, e, {1., 0., 0., 0.},
                          1);
    internal::IntegralWorkspace pack;
    pack.ERI = xt::zeros<double>({4, 4, 4, 4});
    pack.ERI(2, 3, 0, 1) = 2.;
    pack.ERI(2, 0, 3, 1) = 5.;
    // Alpha 2->3 couples to 0->1 with two factors of 0.6 for alpha
    // and one factor of 0.8 for beta. Only equal spins exchange.
    const UnrestrictedCasida j(det, pack, 7,
                               UnrestrictedCasida::Kernel::Coulomb);
    const UnrestrictedCasida jk(det, pack, 7, hf);
    EXPECT_NEAR(j.A(3, 0), 2. * 0.36, 1e-14);
    EXPECT_NEAR(jk.A(3, 0), (2. - 5.) * 0.36, 1e-14);
    EXPECT_DOUBLE_EQ(j.A(3, 4), 1.6);
    EXPECT_DOUBLE_EQ(jk.A(3, 4), 1.6);
    EXPECT_DOUBLE_EQ(jk.A(5, 3), -1.2);
}

TEST(UnrestrictedCasida, ConstructorRejectsFractionalOccupations) {
    const RealMatrix c = xt::eye<double>(2);
    SlaterDeterminant det(c, {0., 1.}, {0.5, 0.5}, 1, c, {0., 1.}, {0., 0.}, 0);
    internal::IntegralWorkspace pack;
    EXPECT_THROW(UnrestrictedCasida(det, pack, 1, hf), std::invalid_argument);
}

TEST(UnrestrictedCasida, ConstructorChecksCapacityBeforeBuildingIntegrals) {
    const RealMatrix c = xt::eye<double>(46);
    RealVector f = xt::zeros<double>({46});
    for (int i = 0; i < 23; ++i)
        f(i) = 1.;
    const RealVector zero = xt::zeros<double>({46});
    SlaterDeterminant det(c, zero, f, 23, c, zero, zero, 0);
    internal::IntegralWorkspace pack;
    EXPECT_THROW(UnrestrictedCasida(det, pack, 1, hf), std::runtime_error);
}

TEST(UnrestrictedCasida, TdaSelectsNormalizedPositiveRootsWithEmptyBeta) {
    const RealMatrix c = xt::eye<double>(3);
    const RealVector e = {0., 0.001, 2.};
    SlaterDeterminant det(c, e, {1., 0., 0.}, 1, c, e, {0., 0., 0.}, 0);
    internal::IntegralWorkspace pack;
    pack.ERI = xt::zeros<double>({3, 3, 3, 3});
    const auto roots = UnrestrictedCasida(det, pack, 1, hf).tda();
    EXPECT_DOUBLE_EQ(roots.omega(0), 2.);
    EXPECT_DOUBLE_EQ(std::abs(roots.X(0, 1)), 1.);
    EXPECT_THROW(UnrestrictedCasida(det, pack, 2, hf).tda(),
                 std::runtime_error);
}

TEST(UnrestrictedCasida, TransitionDipolesSumSpinsCoherently) {
    internal::TDHFPack::Roots roots;
    const double a = std::sqrt(0.5);
    roots.X = {{a, a}, {a, -a}};
    roots.Y = xt::zeros<double>({2, 2});
    auto d = UnrestrictedCasida::transition_dipoles(
        roots, {{1., 0., 0.}, {1., 0., 0.}});
    EXPECT_NEAR(d(0, 0), 2 * a, 1e-14);
    EXPECT_NEAR(d(1, 0), 0., 1e-14);
}
} // namespace
