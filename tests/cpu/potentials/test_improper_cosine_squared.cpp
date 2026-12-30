#include "atomiverse/cpu/potentials/improper_cosine_squared.h"

#include <gtest/gtest.h>

#include <algorithm>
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

TEST(ImproperCosineSquared, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(cpu::ImproperCosineSquared({}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperCosineSquared({1, 2}, {0}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperCosineSquared({1}, {0, 1}), std::invalid_argument);
    for (double invalid : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(cpu::ImproperCosineSquared({invalid}, {0}), std::invalid_argument);
        EXPECT_THROW(cpu::ImproperCosineSquared({1}, {invalid}), std::invalid_argument);
    }
}

namespace
{
void set_outer_bonds(cpu::Frame& f)
{
    f.box = cpu::Box::cubic(12);
    f.rebuild_tag_index(0, 4);
    f.add_improper(0, 1, 2, 3, 0);
    // a=(1,0,0), b=(1,1,0), separated by a step in z.
    f.span(kAtom_x)[1] = 1;
    f.span(kAtom_z)[2] = 1;
    f.span(kAtom_x)[3] = 1;
    f.span(kAtom_y)[3] = 1;
    f.span(kAtom_z)[3] = 1;
}
} // namespace

TEST(ImproperCosineSquared, LaunchProjectsForcesAndHonorsIndependentRequests)
{
    cpu::Context ctx;
    cpu::Frame f(4);
    set_outer_bonds(f);
    cpu::ImproperCosineSquared term({4}, {0});
    term.build({ctx, f});
    // c=1/√2 gives U=1. Projecting b perpendicular to a gives FI=(0,2,0),
    // projecting a perpendicular to b gives FK=(1,-1,0). Wxy=−2+1=−1.
    for (bool force : {false, true})
    {
        for (bool stress : {false, true})
        {
            f.meta.get(kEnergy) = 1;
            f.meta.get(kEnergyImproper) = 2;
            f.meta.get(kStress).fill(0);
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                std::fill_n(f.span(key).data(), 4, 0.);
            term.launch({ctx, f, 0, 0, force, stress});
            EXPECT_NEAR(f.meta.get(kEnergy), 2, 1e-14);
            EXPECT_NEAR(f.meta.get(kEnergyImproper), 3, 1e-14);
            EXPECT_EQ(f.span(kAtom_fx)[0], 0);
            EXPECT_NEAR(f.span(kAtom_fy)[0], force ? 2 : 0, 1e-14);
            EXPECT_NEAR(f.span(kAtom_fx)[2], force ? 1 : 0, 1e-14);
            EXPECT_NEAR(f.span(kAtom_fy)[2], force ? -1 : 0, 1e-14);
            EXPECT_NEAR(f.meta.get(kStress)[3], stress ? -1 : 0, 1e-14);
        }
    }
}

TEST(ImproperCosineSquared, LaunchRejectsZeroOuterLengths)
{
    cpu::Context ctx;
    cpu::Frame f(4);
    set_outer_bonds(f);
    cpu::ImproperCosineSquared term({4}, {0});
    term.build({ctx, f});
    f.span(kAtom_x)[1] = 0;
    EXPECT_THROW(term.launch({ctx, f}), std::runtime_error);
    f.span(kAtom_x)[1] = 1;
    f.span(kAtom_x)[3] = 0;
    f.span(kAtom_y)[3] = 0;
    EXPECT_THROW(term.launch({ctx, f}), std::runtime_error);
}

TEST(ImproperCosineSquared, LaunchRebindsAfterInvalidTopologyAndTupleInsertion)
{
    cpu::Context ctx;
    cpu::Frame f(4);
    set_outer_bonds(f);
    cpu::ImproperCosineSquared term({4}, {0});
    term.build({ctx, f});
    term.launch({ctx, f});
    cpu::Frame other(f);
    other.span(kAtom_improper_type)(1, 0) = 1;
    EXPECT_THROW(term.launch({ctx, other}), std::runtime_error);
    other.span(kAtom_improper_type)(1, 0) = 0;
    other.span(kAtom_num_improper)[1] = -1;
    EXPECT_THROW(term.launch({ctx, other}), std::runtime_error);
    other.span(kAtom_num_improper)[1] = 1;
    other.span(kAtom_improper_atom)(1, 0) = 99;
    EXPECT_THROW(term.launch({ctx, other}), std::runtime_error);
    term.launch({ctx, f});
    EXPECT_NEAR(f.meta.get(kEnergy), 2, 1e-14);
    f.add_improper(3, 2, 1, 0, 0);
    term.launch({ctx, f});
    EXPECT_NEAR(f.meta.get(kEnergy), 4, 1e-14);
}

TEST(ImproperCosineSquared, LaunchImagesBothEndpointsAroundOwner)
{
    cpu::Context ctx;
    cpu::Frame f(4);
    set_outer_bonds(f);
    // J at x=1, K at x=-3 and L at x=5. The owner images give b=(8,1,0),
    // while wrapping L-K independently would give (-4,1,0).
    f.span(kAtom_x)[2] = 9;
    f.span(kAtom_x)[3] = 5;
    cpu::ImproperCosineSquared term({2}, {0});
    term.build({ctx, f});
    term.launch({ctx, f});
    EXPECT_NEAR(f.meta.get(kEnergy), 64. / 65, 1e-14);
}
