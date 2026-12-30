#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/improper_distance.h"
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>

namespace
{
using namespace ATV;

struct ImproperDistance : testing::Test
{
    cpu::Frame frame{4};
    cpu::Context ctx;
    cpu::ImproperDistance term{{0, 2.75}, {0, 1.125}};

    void SetUp() override
    {
        frame.box = cpu::Box::orthorhombic(12, 13, 14);
        constexpr double xyz[][3] = {{.25, 1.25, 2.5}, {11.75, 1, 2}, {.75, 1, 2}, {11.75, 2, 2}};
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_x)[i] = xyz[i][0];
            frame.span(kAtom_y)[i] = xyz[i][1];
            frame.span(kAtom_z)[i] = xyz[i][2];
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
        }
        frame.rebuild_tag_index(0, 4);
        frame.add_improper(1, 2, 3, 4, 1);
        term.build({ctx, frame});
    }
};

TEST_F(ImproperDistance, ConstructorRejectsInvalidCoefficients)
{
    EXPECT_THROW(cpu::ImproperDistance({}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperDistance({1}, {1, 2}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperDistance({NAN}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperDistance({1}, {INFINITY}), std::invalid_argument);
}

TEST_F(ImproperDistance, LaunchAccumulatesOnlyRequestedOutputs)
{
    // LAMMPS 22 Jul 2025 Update 4, LJ units, pair_style zero 4, improper_style
    // distance, improper_coeff 1 2.75 1.125, coordinates and tags in SetUp.
    // run 0, thermo_modify norm no: pe, eimp, fz by tag, pzz * vol at rest.
    constexpr double fz[] = {-3.3125, .828125, 1.65625, .828125};
    for (bool forces : {false, true})
    {
        for (bool stress : {false, true})
        {
            frame.meta.get(kEnergy) = 1;
            frame.meta.get(kEnergyImproper) = 0;
            frame.meta.get(kStress).fill(2);
            for (int i = 0; i < 4; ++i)
                frame.span(kAtom_fz)[i] = 3;
            term.launch({ctx, frame, 0, 0, forces, stress});
            EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 1.7578125);
            EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyImproper), .7578125);
            EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[2], stress ? .34375 : 2);
            for (int i = 0; i < 4; ++i)
                EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[i], 3 + (forces ? fz[i] : 0));
        }
    }
}

TEST_F(ImproperDistance, LaunchImagesVirialLegsIndependently)
{
    // Relative to B the projection of A on BC has weight -5.5.
    // The C-A image is -5.5 instead of +6.5, so W_xz = -12 F_Cz.
    frame.span(kAtom_x)[0] = 6.25;
    frame.meta.get(kStress).fill(0);
    term.launch({ctx, frame, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[4], 12 * 5.5 * 3.3125);
}

TEST_F(ImproperDistance, LaunchRejectsUnknownType)
{
    frame.span(kAtom_improper_type)(1, 0) = 2;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
}

TEST_F(ImproperDistance, LaunchRejectsInvalidCount)
{
    frame.span(kAtom_num_improper)[1] = -1;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
}

TEST_F(ImproperDistance, LaunchRebuildsAfterMissingTagOnAnotherFrame)
{
    term.launch({ctx, frame});
    cpu::Frame broken(frame);
    broken.span(kAtom_improper_atom)(1, 2) = 42;
    EXPECT_THROW(term.launch({ctx, broken}), std::runtime_error);
    frame.meta.get(kEnergy) = 0;
    term.launch({ctx, frame});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), .7578125);
}

TEST_F(ImproperDistance, LaunchResolvesMovedPartners)
{
    term.launch({ctx, frame});
    std::swap(frame.span(kAtom_tag)[0], frame.span(kAtom_tag)[2]);
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        std::swap(frame.span(key)[0], frame.span(key)[2]);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 4);
    frame.span(kAtom_fz)[2] = 0;
    term.launch({ctx, frame});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[2], -3.3125);
}

TEST_F(ImproperDistance, LaunchRejectsCollinearPlaneEvenForEnergyOnly)
{
    frame.span(kAtom_y)[3] = 1;
    frame.span(kAtom_x)[3] = 1.75;
    EXPECT_THROW(term.launch({ctx, frame, 0, 0, false, false}), std::runtime_error);
}

TEST_F(ImproperDistance, LaunchRejectsNonfinitePlane)
{
    frame.span(kAtom_y)[3] = INFINITY;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
}
} // namespace
