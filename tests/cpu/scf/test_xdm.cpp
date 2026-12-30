#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/scf/xdm.h"
#include <gtest/gtest.h>
namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
TEST(XDM, ConstructorRejectsMissingOrInvalidReferences)
{
    EXPECT_THROW(XDM(BasisSet::STO3G, 1, 1, {}), std::invalid_argument);
    EXPECT_THROW(XDM(BasisSet::STO3G, 1, 1, {{1, 0, 1, {{1, 0, 0, 0}}}}), std::invalid_argument);
}
TEST(XDM, ConstructorValidatesNativeParameters)
{
    EXPECT_NO_THROW(XDM(BasisSet::STO3G, 0.754, 1.102));
    EXPECT_THROW(XDM(BasisSet::Pople631G, 0.754, 1.102), std::invalid_argument);
    EXPECT_THROW(XDM(BasisSet::STO3G, 0.754, 0), std::invalid_argument);
}
TEST(XDM, CalcEnergyRejectsUnsupportedElement)
{
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 6;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    SlaterDeterminant det(xt::zeros<double>({5, 3}), RealVector{-1., -0.5, -0.1}, RealVector{1., 1., 1.}, 3);
    XDM xdm(BasisSet::STO3G, 0.754, 1.102);
    EXPECT_THROW(xdm.calc_energy(frame, det), std::invalid_argument);
}
TEST(XDM, RunRejectsInvalidDeterminants)
{
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_atomic_number)[i] = 1;
        f.span(kAtom_x)[i] = i;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
    }
    XDM x(BasisSet::STO3G, 0, 1, {{1, 1, 1, {{0, 0, 1, 0}}}});
    SlaterDeterminant d(RealMatrix{{1., 0.}, {0., 1.}}, RealVector{0., 1.}, RealVector{.5, .5}, 1);
    EXPECT_THROW(x.calc_energy(f, d), std::invalid_argument);
    SlaterDeterminant unnormalized(RealMatrix{{2., 0.}, {0., 1.}}, RealVector{0., 1.}, RealVector{1., 0.}, 1);
    EXPECT_THROW(x.calc_energy(f, unnormalized), std::runtime_error);
}
TEST(XDM, RunPartitionsBothSpinsAndAttracts)
{
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_atomic_number)[i] = 1;
        f.span(kAtom_x)[i] = i;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
    }
    // Localized doubly occupied H 1s. Unit-normalize the raw contraction.
    RealMatrix c = xt::zeros<double>({2, 1});
    c(0, 0) = 0.15432897070298 / 0.15432897;
    SlaterDeterminant d(c, RealVector{0.}, RealVector{1.}, 1);
    XDM x(BasisSet::STO3G, 0, units::kBohrInAngstrom, {{1, 1, 1, {{0, 0, 1, 0}}}});
    EXPECT_LT(x.calc_energy(f, d), 0);
    auto a = x.atoms();
    EXPECT_NEAR(a[0].population + a[1].population, 2, 1e-4);
    EXPECT_GT(x.forces()[0][0], 0);
    EXPECT_DOUBLE_EQ(x.forces()[0][0], -x.forces()[1][0]);
    EXPECT_NEAR(x.forces()[0][1], 0, 1e-14);
    EXPECT_DOUBLE_EQ(x.pair(0, 1).radius, 1);
    EXPECT_DOUBLE_EQ(x.pair(0, 1).c8, x.pair(1, 0).c8);
    EXPECT_NEAR(x.pair(0, 0).c6, 0.5 * a[0].m1 * a[0].alpha, 1e-14);
}
} // namespace
