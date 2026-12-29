#include "atomiverse/cpu/potentials/pair_local_density.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
using cpu::PairLocalDensity;
namespace pt = atv_test::potentials;

TEST(PairLocalDensity, LaunchUsesOnlySelectedDirection)
{
    // r²=25 midway between 1 and 49 gives w=1/2. Two clamped knots
    // give F=3w²-2w³, F'=3/2 and -2 F' dw/ds=3/32.
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_x)[1] = 5;
    f.span(kAtom_type)[0] = 51;
    f.span(kAtom_type)[1] = 7;
    PairLocalDensity pair({{1, 7, {7}, {51}, 0, 1, {0, 1}}});
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    EXPECT_DOUBLE_EQ(energy, .5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], -15. / 32);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 15. / 32);
    EXPECT_DOUBLE_EQ(stress.v[0], 75. / 32);
}
} // namespace
