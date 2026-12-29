#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "atomiverse/cpu/potentials/pair_gauss.h"
#include "cpu/potentials/pair_virial_helpers.h"

namespace
{
using namespace ATV;
using cpu::PairGauss;
namespace pt = atv_test::potentials;

TEST(PairGauss, LaunchRetainsDistinctOverlappingSites)
{
    cpu::Frame f(2);
    PairGauss pair(2, 1, 3);
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    // U(0) = -A, with zero gradient and virial by symmetry.
    EXPECT_EQ(energy, -2);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_EQ(stress.trace(), 0);
}
} // namespace
