#include "atomiverse/cpu/potentials/improper_cosine_squared.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

using namespace ATV;

TEST(ImproperCosineSquared, LaunchMatchesShiftedOuterBonds)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, periodic 12 x 13 x 14, pair_style zero 4,
    // improper_style cossq, improper_coeff 1 3.25 27, single/improper 1 1 2 3 4.
    // run 0, thermo_modify norm no: pe, eimp, gather_atoms f, volume * pressure NULL improper.
    cpu::Frame frame(4);
    frame.box = cpu::Box::orthorhombic(12, 13, 14);
    constexpr double xyz[][3] = {{11.5, 1, 2}, {.375, 1.5, 1.625}, {.5, 2, 2.75}, {11.875, 2.875, 3.25}};
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    frame.rebuild_tag_index(0, 4);
    frame.add_improper(0, 1, 2, 3, 0);
    cpu::Context runtime;
    cpu::ImproperCosineSquared term({3.25}, {27 * std::numbers::pi / 180});
    term.build({runtime, frame});
    term.launch({runtime, frame});
    constexpr double energy = 0.08903377174001974;
    EXPECT_NEAR(frame.meta.get(kEnergy), energy, 1e-8 * energy);
    EXPECT_EQ(frame.meta.get(kEnergyImproper), frame.meta.get(kEnergy));
    constexpr double fi[] = {-0.23883807540190602, 0.5986068218933847, 0.24085358658673225};
    constexpr double fk[] = {0.44330048781816506, 0.4084993280268324, -0.16074821427425048};
    int d = 0;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const auto f = frame.span(key);
        EXPECT_NEAR(f[0], fi[d], 1e-8 * std::abs(fi[d]));
        EXPECT_NEAR(f[2], fk[d], 1e-8 * std::abs(fk[d]));
        EXPECT_EQ(f[0], -f[1]);
        EXPECT_EQ(f[2], -f[3]);
        ++d;
    }
    constexpr double virial[] = {0.4860461208630209,  -0.6567403229701707, 0.1706942021071498,
                                 -0.2684688891399413, -0.3112145221847973, 0.020227894196603036};
    for (int v = 0; v < 6; ++v)
        EXPECT_NEAR(frame.meta.get(kStress)[v], virial[v], 1e-8 * std::abs(virial[v]));
}
