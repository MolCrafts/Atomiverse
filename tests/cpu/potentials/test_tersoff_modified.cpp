#include "atomiverse/cpu/potentials/tersoff_modified.h"
#include "tersoff_helpers.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

namespace
{
using namespace ATV;
using cpu::TersoffModified;
constexpr auto record = "Si Si Si 1 0 0 1 1 0 2 3 .25 0 0 1 1 0 1 0 0\n";

TEST(TersoffModified, ConstructorRejectsInvalidRecords)
{
    EXPECT_THROW(TersoffModified(std::string(record) + record, {{14, "Si"}}), std::invalid_argument);
    EXPECT_THROW(TersoffModified(record, {{14, "Si"}, {6, "C"}}), std::invalid_argument);
    EXPECT_THROW(TersoffModified(record, {{14, "Si"}, {6, "Si"}}), std::invalid_argument);
    EXPECT_THROW(TersoffModified(record, {{14, "Si"}}, 3.25), std::invalid_argument);
    for (const auto* text :
         {"# UNITS: real\n", "Si Si Si 1 0", "Si Si Si 2 0 0 1 1 0 2 3 .25 0 0 1 1 0 1 0 0",
          "Si Si Si 1 0 0 0 1 0 2 3 .25 0 0 1 1 0 1 0 0", "Si Si Si 1 0 0 1 1 0 2 3 .25 0 0 0 1 0 1 0 0",
          "Si Si Si 1 0 0 1 1 0 2 3 .25 0 0 1 1 0 0 0 0", "Si Si Si 1 0 0 1 1 0 2 3 0 0 0 1 1 0 1 0 0",
          "Si Si Si 1 0 0 1 1 0 2 3 .25 0 0 1 1 0 1 0 nan"})
        EXPECT_THROW(TersoffModified(text, {{14, "Si"}}), std::invalid_argument);
}

TEST(TersoffModified, LaunchSelectsOrderedEnvironmentWithUnusedBondFields)
{
    std::string text;
    for (char i : {'A', 'B'})
    {
        for (char j : {'A', 'B'})
        {
            for (char k : {'A', 'B'})
            {
                text += std::string(1, i) + " " + j + " " + k + " ";
                if (j == k)
                {
                    text += "1 0 0 1 1 0 2 3 .25 0 0 1 1 0 1 0 0\n";
                }
                else if (j == 'B')
                {
                    text += "1 0 0 0 0 0 0 3.25 .25 0 0 0 3 0 1 0 0\n";
                }
                else
                {
                    text += "1 0 0 0 0 0 0 3 .25 0 0 0 8 0 1 0 0\n";
                }
            }
        }
    }
    TersoffModified term(text, {{14, "A"}, {6, "B"}});
    EXPECT_DOUBLE_EQ(term.neighbor_cutoff(), 3.5);
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(12);
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = i == 0 ? 6 : 14;
        frame.span(kAtom_x)[i] = 3 + 2 * i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 5;
    }
    test::launch_tersoff(term, frame);
    // B-A-A. Each outer bond has b=1. The centre sees zeta=3 and 8.
    EXPECT_NEAR(frame.meta.get(kEnergy), -2 - 0.5 - 1. / 3, 1e-14);
}

TEST(TersoffModified, LaunchDifferentiatesShiftedSwitchForIndependentRequests)
{
    TersoffModified term(record, {{14, "Si"}}, -.25);
    // With zero coordination E=-2f. At R the slope is 3 pi/(4D).
    for (double r : {3., 3.25, 3.5})
    {
        for (bool forces : {false, true})
        {
            for (bool stress : {false, true})
            {
                cpu::Frame frame(2);
                frame.box = cpu::Box::cubic(12);
                for (int i = 0; i < 2; ++i)
                {
                    frame.span(kAtom_tag)[i] = i + 1;
                    frame.span(kAtom_atomic_number)[i] = 14;
                    frame.span(kAtom_x)[i] = 4 + r * i;
                    frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 4;
                }
                test::launch_tersoff(term, frame, forces, stress);
                const double slope = r == 3.25 ? 3 * std::numbers::pi : 0;
                EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), r == 3 ? -2 : r == 3.25 ? -1 : 0);
                EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], forces ? slope : 0);
                EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], forces ? -slope : 0);
                EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[0], stress ? -r * slope : 0);
            }
        }
    }
}

TEST(TersoffModified, LaunchIncludesEveryLegBeyondCache)
{
    // Each directed bond sees 68 unit terms. eta=2, n=1 gives b=1/sqrt(1+68^2).
    TersoffModified term("Si Si Si 1 0 0 2 1 0 2 3 .25 0 0 1 1 0 1 0 0", {{14, "Si"}});
    cpu::Frame frame(70);
    frame.box = cpu::Box::cubic(12);
    for (int i = 0; i < 70; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = 14;
        frame.span(kAtom_x)[i] = 4 + .02 * i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 4;
    }
    test::launch_tersoff(term, frame);
    EXPECT_NEAR(frame.meta.get(kEnergy), -70. * 69 / std::sqrt(1 + 68 * 68), 1e-10);
}
} // namespace
