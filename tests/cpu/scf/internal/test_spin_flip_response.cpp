/// @file Tests of bare exchange products and the indefinite projected spectrum.
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/spin_flip_response.h"
#include <array>
#include <gtest/gtest.h>

using namespace ATV;
using namespace ATV::cpu::scf;

namespace
{
// PySCF 2.15.1 int2e, Cartesian STO-3G, NORMALIZE_GTO=False,
// H2 at 0.74 * 1.8897261245650618 Bohr. Entries (00|00), (00|11),
// (01|01), (00|01) in Ha. The AO pair order is 01, 00, 10.
constexpr double self = 0.7746059298062673;
constexpr double direct = 0.56999487185769826;
constexpr double exchange = 0.29759054552702718;
constexpr double mixed = 0.4445911156324999;
class SpinFlipResponseTest : public testing::Test
{
  protected:
    cpu::Frame frame{2};
    const RealMatrix o = {{1.}, {0.}}, v = {{0., 1.}, {1., 0.}}, s = {{0.}, {1.}};
    const RealVector gaps = {1., 2., 3.};
    void SetUp() override
    {
        for (int i = 0; i < 2; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = 1;
            frame.span(kAtom_x)[i] = 0.;
            frame.span(kAtom_y)[i] = 0.;
            frame.span(kAtom_z)[i] = .74 * i;
        }
        frame.box = cpu::Box::cubic(20.);
    }
};
} // namespace

TEST_F(SpinFlipResponseTest, ApplyKeepsNonsymmetricExchangeAndRectangularCoupling)
{
    const internal::IntegralWorkspace ints(frame, BasisSet::STO3G);
    const RealMatrix trials = {{0., 1., -1.}, {0., 2., 0.}, {0., -3., 2.}};
    for (double mb : {0., 4000.})
    {
        internal::ExactJK jk;
        jk.prepare(ints.view(), mb);
        ASSERT_EQ(jk.cached(), mb > 0.);
        const internal::SpinFlipResponse action(jk, {o, v}, {o, s}, gaps);
        RealMatrix result = xt::ones<double>({3, 3});
        action.apply(trials, result, 1, 3);
        EXPECT_EQ(result(0, 0), 1.);
        EXPECT_NEAR(result(0, 1), 1. - direct - 2. * mixed + 3. * exchange, 1e-12);
        EXPECT_NEAR(result(1, 1), 2. * (2. - self) + 2. * mixed, 1e-12);
        EXPECT_NEAR(result(2, 1), -exchange - 2. * mixed - 3. * (3. - direct), 1e-12);
        EXPECT_NEAR(result(0, 2), direct - 1. - 2. * exchange, 1e-12);
        EXPECT_NEAR(result(1, 2), -mixed, 1e-12);
        EXPECT_NEAR(result(2, 2), exchange + 2. * (3. - direct), 1e-12);
    }
}

TEST_F(SpinFlipResponseTest, DiagonalUsesCoulombIntegralsOfBothSectors)
{
    const internal::IntegralWorkspace ints(frame, BasisSet::STO3G);
    internal::ExactJK jk;
    jk.prepare(ints.view());
    const internal::SpinFlipResponse action(jk, {o, v}, {o, s}, gaps);
    const auto diag = action.diagonal();
    EXPECT_NEAR(diag(0), 1. - direct, 1e-12);
    EXPECT_NEAR(diag(1), 2. - self, 1e-12);
    EXPECT_NEAR(diag(2), 3. - direct, 1e-12);
}

TEST(SpinFlipResponse, SmallIncludesBothDenseCrossovers)
{
    EXPECT_TRUE(internal::SpinFlipResponse::small(512, true));
    EXPECT_FALSE(internal::SpinFlipResponse::small(513, true));
    EXPECT_TRUE(internal::SpinFlipResponse::small(256, false));
    EXPECT_FALSE(internal::SpinFlipResponse::small(257, false));
}

TEST(SpinFlipModes, ConstructorRejectsComplexZeroAndNegativeMetricPoles)
{
    // The final JH block [[2,1],[-1,2]] has eigenvalues 2 ± i.
    RealMatrix h = xt::zeros<double>({8, 8});
    const std::array signs = {1, 1, -1, 1, 1, 1, 1, -1};
    h(0, 0) = 3.;
    h(1, 1) = 1e-8;
    h(2, 2) = -.25;
    h(3, 3) = h(4, 4) = .5;
    h(5, 5) = -1.;
    h(6, 6) = 2.;
    h(7, 7) = -2.;
    h(6, 7) = h(7, 6) = 1.;
    const internal::SpinFlipModes modes(h, signs);
    ASSERT_EQ(modes.physical.size(), 3u);
    EXPECT_DOUBLE_EQ(modes.real(modes.physical[0]), .5);
    EXPECT_DOUBLE_EQ(modes.real(modes.physical[1]), .5);
    EXPECT_DOUBLE_EQ(modes.real(modes.physical[2]), 3.);
}
