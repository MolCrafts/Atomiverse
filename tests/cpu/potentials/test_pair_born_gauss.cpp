#include "atomiverse/cpu/potentials/pair_born_gauss.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
using cpu::PairBornGauss;
namespace pt = atv_test::potentials;

TEST(PairBornGauss, LaunchMatchesSignedRadialForce)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, born/gauss 5, coeff 100 2 1 4 2.
    // Dimer (1,3,4), (3.3,3,4). Unnormalized pe, first fx and volume times pair pxx.
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(12);
    frame.span(kAtom_x)[1] = 2.3;
    PairBornGauss pair(100, 2, 1, 4, 2, 5);
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, frame, energy, stress);
    EXPECT_NEAR(energy, 0.30750724839232724, 1e-14);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], -0.3359439663562429, 1e-14);
    EXPECT_NEAR(stress.v[0], 0.7726711226193584, 1e-14);
}
} // namespace
