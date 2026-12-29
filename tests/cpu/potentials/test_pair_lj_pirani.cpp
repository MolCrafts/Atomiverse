#include <gtest/gtest.h>

#include "atomiverse/cpu/potentials/pair_lj_pirani.h"
#include "cpu/potentials/pair_virial_helpers.h"

namespace
{
using namespace ATV;
using cpu::PairLJPirani;
namespace pt = atv_test::potentials;

TEST(PairLJPirani, LaunchHasStationaryWellAndStrictCutoff)
{
    for (double r : {1., 9., 9.125})
    {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(24);
        f.span(kAtom_x)[1] = r;
        PairLJPirani pair(4, 8, 6, 1, 1.25, 9);
        double energy = 0;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        EXPECT_EQ(energy, r == 1 ? -1.25 : 0.);
        EXPECT_EQ(f.span(kAtom_fx)[0], 0.);
        EXPECT_EQ(f.span(kAtom_fx)[1], 0.);
        EXPECT_EQ(stress.trace(), 0.);
    }
}
} // namespace
