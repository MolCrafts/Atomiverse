#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include <gtest/gtest.h>

namespace ATV::cpu::gpw {
TEST(D3MolecularWorkspace, EvaluateSwitchesEnergyAndRadialForceTogether) {
    D3MolecularWorkspace w;
    w.resize(2);
    w.z = {1, 1};
    w.pos = {{{0, 0, 0}}, {{49.975, 0, 0}}};
    std::vector<std::array<double, 3>> forces(2);
    double energy;
    const auto& ref = d3_molecular_reference();
    w.evaluate(ref, 1, 0, 0, 1, 25, 50, energy, forces);
    const double full = energy;
    const double radial = forces[1][0];
    ASSERT_LT(full, 0);
    w.evaluate(ref, 1, 0, 0, 1, 25, 50, energy, forces, nullptr, .05);
    // At the midpoint s=1/2 and ds/dr=-15/(8 width).
    EXPECT_NEAR(energy, full / 2, 1e-21);
    EXPECT_NEAR(forces[1][0], radial / 2 + full * 1.875 / .05, 1e-19);
    EXPECT_DOUBLE_EQ(forces[0][0], -forces[1][0]);
    w.pos[1][0] = 50;
    w.evaluate(ref, 1, 0, 0, 1, 25, 50, energy, forces, nullptr, .05);
    EXPECT_EQ(energy, 0);
    EXPECT_EQ(forces[1][0], 0);
}
} // namespace ATV::cpu::gpw
