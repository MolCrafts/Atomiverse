#include "atomiverse/cpu/potentials/improper_cosine_squared.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

using namespace ATV;

TEST(ImproperCosineSquared, LaunchMatchesShiftedOuterBonds)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, periodic 12 x 13 x 14, pair_style zero 4,
    // improper_style cossq, improper_coeff 1 3.25 phase (degrees), single/improper in the orders below.
    // run 0, thermo_modify norm no: pe, eimp, gather_atoms f, volume * pressure NULL improper.
    struct Reference
    {
        double energy;
        std::array<double, 3> fi, fk;
        std::array<double, 6> virial;
    };
    constexpr Reference positive{0.08903377174001974,
                                 {-0.23883807540190602, 0.5986068218933847, 0.24085358658673225},
                                 {0.44330048781816506, 0.4084993280268324, -0.16074821427425048},
                                 {0.4860461208630209, -0.6567403229701707, 0.1706942021071498, -0.2684688891399413,
                                  -0.3112145221847973, 0.020227894196603036}};
    constexpr Reference negative{0.6843615967760243,
                                 {0.6621692248172365, -1.6596140065039597, -0.6677571507650614},
                                 {-1.229033268191017, -1.1325484134919093, 0.4456681383720697},
                                 {-1.3475438643344675, 1.8207868650574004, -0.47324300072293285, 0.7443194972585215,
                                  0.8628300934019723, -0.056081045693030296}};
    constexpr Reference zero{0.08808183183183187,
                             {0.2375578280983687, -0.5953981008035063, -0.23956253550848153},
                             {-0.4409242575909244, -0.4063096429763098, 0.1598865532198866},
                             {-0.4834407605804003, 0.6532199880060242, -0.1697792274256239, 0.2670298113428744,
                              0.30954631433235047, -0.02011946631316}};
    const auto check = [](double phase, std::array<int, 4> order, bool mirror, const Reference& ref, bool mixed = false,
                          int copies = 1) {
        cpu::Frame frame(mixed ? 8 : 4);
        frame.box = cpu::Box::orthorhombic(12, 13, 14);
        // In the mixed case a second type sits at its 45-degree phase minimum.
        constexpr double xyz[][3] = {{11.5, 1, 2}, {.375, 1.5, 1.625}, {.5, 2, 2.75}, {11.875, 2.875, 3.25},
                                     {11.5, 1, 2}, {.5, 1, 2},         {.75, 1.5, 3}, {11.75, 2.5, 3}};
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            frame.span(kAtom_x)[i] = xyz[i][0];
            frame.span(kAtom_y)[i] = xyz[i][1];
            frame.span(kAtom_z)[i] = mirror ? 14 - xyz[i][2] : xyz[i][2];
        }
        frame.rebuild_tag_index(0, frame.nlocal());
        // Repeated terms share all four force rows within a batch and across its tail.
        for (int i = 0; i < copies; ++i)
            frame.add_improper(order[0], order[1], order[2], order[3], 0);
        if (mixed)
            frame.add_improper(4, 5, 6, 7, 1);
        cpu::Context runtime;
        cpu::ImproperCosineSquared term({3.25, 3.25}, {phase * std::numbers::pi / 180, std::numbers::pi / 4});
        term.build({runtime, frame});
        term.launch({runtime, frame});
        EXPECT_NEAR(frame.meta.get(kEnergy), copies * ref.energy, 1e-8 * ref.energy);
        EXPECT_EQ(frame.meta.get(kEnergyImproper), frame.meta.get(kEnergy));
        int d = 0;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            const auto f = frame.span(key);
            const double sign = mirror && d == 2 ? -1 : 1;
            EXPECT_NEAR(f[0], copies * sign * ref.fi[d], 1e-8 * std::abs(ref.fi[d]));
            EXPECT_NEAR(f[2], copies * sign * ref.fk[d], 1e-8 * std::abs(ref.fk[d]));
            EXPECT_EQ(f[0], -f[1]);
            EXPECT_EQ(f[2], -f[3]);
            if (mixed)
            {
                EXPECT_EQ(f[4], -f[5]);
                EXPECT_EQ(f[6], -f[7]);
                EXPECT_NEAR(f[4], 0, 1e-15);
                EXPECT_NEAR(f[6], 0, 1e-15);
            }
            ++d;
        }
        for (int v = 0; v < 6; ++v)
        {
            const double sign = mirror && v >= 4 ? -1 : 1;
            EXPECT_NEAR(frame.meta.get(kStress)[v], copies * sign * ref.virial[v], 1e-8 * std::abs(ref.virial[v]));
        }
    };
    check(27, {0, 1, 2, 3}, false, positive);
    check(27, {0, 1, 2, 3}, false, positive, true);
    check(27, {0, 1, 2, 3}, true, positive);
    check(27, {0, 1, 2, 3}, false, positive, true, 9);
    check(27, {3, 2, 1, 0}, false, positive);
    check(27, {1, 0, 2, 3}, false, negative);
    check(-27, {0, 1, 2, 3}, false, negative);
    check(0, {0, 1, 2, 3}, false, zero);
}

TEST(ImproperCosineSquared, LaunchHandlesCollinearOuterBonds)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, periodic, pair_style zero 5.9, improper_style cossq,
    // improper_coeff 1 2 0, run 0, thermo_modify norm no: eimp and gather_atoms f.
    // Only the diagonal rounds beyond |cos θ| = 1 in double precision.
    for (int sign : {-1, 1})
    {
        for (int diagonal : {0, 1})
        {
            cpu::Frame frame(4);
            frame.box = cpu::Box::orthorhombic(12, 13, 14);
            int d = 0;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            {
                auto x = frame.span(key);
                const int step = d == 0 ? 1 : diagonal;
                x[0] = 2;
                x[1] = 2 + step;
                x[2] = d == 0 ? 5 : 4;
                x[3] = x[2] + sign * step;
                ++d;
            }
            frame.rebuild_tag_index(0, 4);
            frame.add_improper(0, 1, 2, 3, 0);
            cpu::Context ctx;
            cpu::ImproperCosineSquared term({2}, {0});
            term.build({ctx, frame});
            term.launch({ctx, frame});
            const double energy = diagonal ? 0.9980010000000005 : 1.0;
            EXPECT_NEAR(frame.meta.get(kEnergyImproper), energy, 1e-14 * energy);
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                for (int i = 0; i < 4; ++i)
                    EXPECT_EQ(frame.span(key)[i], 0);
            }
        }
    }
}

TEST(ImproperCosineSquared, LaunchVanishesAtShiftedMinimum)
{
    // The imaged bonds (1,0,0) and (-1,1,0) have θ=135°, so δ=45° gives q=0.
    cpu::Frame frame(4);
    frame.box = cpu::Box::orthorhombic(12, 13, 14);
    constexpr double xyz[][3] = {{11.5, 1, 2}, {.5, 1, 2}, {.75, 1.5, 3}, {11.75, 2.5, 3}};
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    frame.rebuild_tag_index(0, 4);
    frame.add_improper(0, 1, 2, 3, 1);
    cpu::Context ctx;
    cpu::ImproperCosineSquared term({3.25, 3.25}, {27 * std::numbers::pi / 180, std::numbers::pi / 4});
    term.build({ctx, frame});
    term.launch({ctx, frame});
    EXPECT_LT(std::abs(frame.meta.get(kEnergy)), 1e-30);
    EXPECT_LT(std::abs(frame.meta.get(kEnergyImproper)), 1e-30);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < 4; ++i)
            EXPECT_NEAR(frame.span(key)[i], 0, 1e-15);
    }
    for (double value : frame.meta.get(kStress))
        EXPECT_NEAR(value, 0, 1e-15);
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
    const auto slots = other.meta.get(kImproperPerAtom);
    other.meta.get(kImproperPerAtom) = slots + 1;
    EXPECT_THROW(term.launch({ctx, other}), std::runtime_error);
    other.meta.get(kImproperPerAtom) = slots;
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
