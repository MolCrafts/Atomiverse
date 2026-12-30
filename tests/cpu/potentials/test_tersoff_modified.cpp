#include "atomiverse/cpu/potentials/tersoff_modified.h"
#include "support/reference.h"
#include "tersoff_helpers.h"
#include <cmath>
#include <format>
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

TEST(TersoffModified, ConstructorRejectsInconsistentOffsetColumns)
{
    const std::string base = record;
    const std::string other = "C C C 1 0 0 1 1 0 2 3 .25 0 0 1 1 0 1 0 0\n";
    EXPECT_THROW(TersoffModified(base + other + "-1", {{14, "Si"}}), std::invalid_argument);
    EXPECT_THROW(TersoffModified(base + "1\n" + other, {{14, "Si"}}), std::invalid_argument);
    for (const auto* suffix : {"nan", "inf", "1e999", "-1.0x", "1 2"})
        EXPECT_THROW(TersoffModified(base + suffix, {{14, "Si"}}), std::invalid_argument);
    // 420 numeric tokens could be either 20 MODC records or 21 MOD records.
    std::string ambiguous;
    for (int i = 0; i < 420; ++i)
        ambiguous += "1 ";
    EXPECT_THROW(TersoffModified(ambiguous, {{1, "1"}}), std::invalid_argument);
}

// LAMMPS 22 Jul 2025 update 4 (2025.7.22.4.0), metal, atomic, p p p,
// 12 x 13 x 14 angstrom, newton on, neighbor 0.3 bin, run 0 post no.
// Inputs are Z, tersoff/mod or tersoff/mod/c coefficients (Si.tersoff.modc
// for silicon) and xyz. Outputs are pe, compute pair epair, pressure NULL
// pair * volume / 1602176.5 and gather_atoms f alongside xyz in tag order.
struct Pin
{
    int z{};
    std::vector<double> coefficients;
    double energy{}, pair{};
    MetaF64x6 stress{};
    xt::xarray<double> atoms;

    void read(atv_test::Reference& in) { in(z, coefficients, energy, pair, stress, atoms); }
};

TEST(TersoffModified, LaunchMatchesSignedRepulsiveOffsets)
{
    const auto pins = atv_test::Reference::load<std::vector<Pin>>("tersoff_mod_c");
    ASSERT_EQ(pins.size(), 21u);
    for (const auto& pin : pins)
    {
        ASSERT_TRUE(pin.z == 6 || pin.z == 14);
        ASSERT_TRUE(pin.coefficients.size() == 17 || pin.coefficients.size() == 18);
        ASSERT_EQ(pin.atoms.shape(1), 6u);
        const char* const label = pin.z == 6 ? "C" : "Si";
        auto text = std::format("{0} {0} {0}", label);
        for (double value : pin.coefficients)
            text += std::format(" {}", value);
        SCOPED_TRACE(text);
        SCOPED_TRACE(pin.energy);
        const auto evaluate = [&](const std::string& table) {
            TersoffModified term(table, {{pin.z, label}});
            EXPECT_EQ(term.neighbor_cutoff(), pin.coefficients[7] + pin.coefficients[8]);
            cpu::Frame frame(static_cast<LocalInt>(pin.atoms.shape(0)));
            frame.box = cpu::Box::orthorhombic(12, 13, 14);
            for (LocalInt i = 0; i < frame.nlocal(); ++i)
            {
                frame.span(kAtom_tag)[i] = i + 1;
                frame.span(kAtom_atomic_number)[i] = pin.z;
                frame.span(kAtom_x)[i] = pin.atoms(i, 0);
                frame.span(kAtom_y)[i] = pin.atoms(i, 1);
                frame.span(kAtom_z)[i] = pin.atoms(i, 2);
            }
            test::launch_tersoff(term, frame);
            return frame;
        };
        const auto frame = evaluate(text);
        EXPECT_NEAR(frame.meta.get(kEnergy), pin.energy, 1e-8 * std::abs(pin.energy));
        EXPECT_NEAR(frame.meta.get(kEnergyPair), pin.pair, 1e-8 * std::abs(pin.pair));
        for (std::size_t d = 0; d < pin.stress.size(); ++d)
            EXPECT_NEAR(frame.meta.get(kStress)[d], pin.stress[d], 1e-8 * std::abs(pin.stress[d]));
        for (LocalInt i = 0; i < frame.nlocal(); ++i)
        {
            const auto row = frame.span(kAtom_tag)[i] - 1;
            int column = 3;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                const double expected = pin.atoms(row, column++);
                EXPECT_NEAR(frame.span(key)[i], expected, 1e-8 * std::abs(expected));
            }
        }
        if (pin.coefficients.size() == 17)
        {
            const auto zero = evaluate(text + " 0");
            EXPECT_EQ(zero.meta.get(kEnergy), frame.meta.get(kEnergy));
            EXPECT_EQ(zero.meta.get(kEnergyPair), frame.meta.get(kEnergyPair));
            EXPECT_EQ(zero.meta.get(kStress), frame.meta.get(kStress));
            for (LocalInt i = 0; i < frame.nlocal(); ++i)
            {
                for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                    EXPECT_EQ(zero.span(key)[i], frame.span(key)[i]);
            }
        }
    }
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
    // E = (c0 - 2) f, with f'(R) = -3 pi / (8D). Use the physical arm for stress.
    for (const auto& [suffix, amplitude] :
         {std::pair{"", -2.0}, std::pair{"# next line\n-2", -4.0}, std::pair{" +4", 2.0}})
    {
        TersoffModified term(std::string(record) + suffix, {{14, "Si"}}, -.25);
        EXPECT_DOUBLE_EQ(term.neighbor_cutoff(), 3.5);
        for (const auto& [r, weight, slope] :
             {std::array{3., 1., 0.}, std::array{3.25, .5, -amplitude * 1.5 * std::numbers::pi},
              std::array{3.5, 0., 0.}})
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
                    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), amplitude * weight);
                    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], forces ? slope : 0);
                    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], forces ? -slope : 0);
                    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[0], stress ? -r * slope : 0);
                }
            }
        }
    }
}

TEST(TersoffModified, LaunchUsesOnlyOwnerBondOffset)
{
    std::string text;
    for (char i : {'A', 'B'})
    {
        for (char j : {'A', 'B'})
        {
            for (char k : {'A', 'B'})
            {
                text += std::string(1, i) + " " + j + " " + k + " 1 0 0 1 1 0 0 3 .25 0 0 1 1 0 1 0 0 ";
                text += i == 'B' && j == 'A' && k == 'A' ? "-1\n" : "4\n";
            }
        }
    }
    TersoffModified term(text, {{14, "A"}, {6, "B"}});
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(12);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = i == 0 ? 14 : 6;
        frame.span(kAtom_x)[i] = 4 + 2 * i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 4;
    }
    // Tags 1 and 2 have odd sum. Tag 2 owns the plateau repulsion, with A = B = 0.
    test::launch_tersoff(term, frame);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), -1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], 0);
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
