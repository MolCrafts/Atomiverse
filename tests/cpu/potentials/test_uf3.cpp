#include "../neighbor/periodic_neighbor_fixture.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/uf3.h"
#include <cmath>
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
using cpu::UF3;
const std::string pair_text = "#UF3 POT UNITS: metal\n2B Si Si 0 3 uk\n4 8\n0 0 0 0 4 4 4 4\n4\n8 0 0 0\n#\n";

TEST(UF3, ConstructorRequiresCompleteTables)
{
    EXPECT_THROW(UF3(pair_text, {{14, "Si"}}), std::invalid_argument);
    EXPECT_THROW(UF3(pair_text + pair_text, {{14, "Si"}}, false), std::invalid_argument);
    EXPECT_THROW(UF3(pair_text, {{14, "Si"}, {6, "Si"}}, false), std::invalid_argument);
    EXPECT_THROW(UF3(pair_text, {{14, "Si"}, {6, "C"}}, false), std::invalid_argument);
}

TEST(UF3, NeighborCutoffExcludesSkin)
{
    UF3 term(pair_text, {{14, "Si"}}, false);
    EXPECT_DOUBLE_EQ(term.neighbor_cutoff(), 4);
}

TEST(UF3, ConstructorRejectsInvalidUnitsSpacingTrimAndDimensions)
{
    for (const auto& [from, to] : std::array<std::pair<std::string, std::string>, 7>{
             {{"metal", "real"},
              {"0 3 uk", "1 3 uk"},
              {"uk", "bad"},
              {"4 8", "4 2147483647"},
              {"0 0 0 0 4 4 4 4", "0 0 0 1 4 4 4 4"},
              {"8 0 0 0", "nan 0 0 0"},
              {"4 8\n0 0 0 0 4 4 4 4\n4\n8", "4 9\n0 0 0 0 1 4 4 4 4\n5\n8 0"}}})
    {
        std::string bad = pair_text;
        bad.replace(bad.find(from), from.size(), to);
        EXPECT_THROW(UF3(bad, {{14, "Si"}}, false), std::invalid_argument) << to;
    }
}

void launch(UF3& term, cpu::Frame& f, bool forces, bool stress)
{
    test::PeriodicNeighborFixture fixture(f, 4.3, term.declare_ghosts());
    auto& ctx = fixture.context;
    ctx.units = units::from_style("metal");
    cpu::NeighborList<> list{4, .3, 1, 0, true};
    list.configure_lists(false, true);
    list.build({ctx, f});
    list.launch({ctx, f, 0, 0});
    term.build({ctx, f});
    // One presence check, species and xyz, then three force columns for
    // each of ForcePass and its bound ChunkForces arena.
    f.begin_resolution_window(1 + 4 + 3 + 3);
    term.launch({ctx, f, 0, 0, forces, stress});
    EXPECT_NO_THROW(f.end_resolution_window("uf3"));
    ctx.md.chunk_forces->flush();
    if (forces)
    {
        ctx.md.comm->reverse_comm({ctx, f, 0, 0});
    }
    term.destroy({ctx, f});
    list.destroy({ctx, f});
}

TEST(UF3, LaunchDifferentiatesDirectedPairsAndExcludesCutoff)
{
    UF3 term(pair_text, {{14, "Si"}}, false);
    // One clamped span gives V2=8(1-r/4)^3. Two directed visits at r=2
    // give E=2 and dE/dr=-3. The image of row 1 lies to the left.
    for (double distance : {2., 4., 4.1})
    {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(16);
        for (int i = 0; i < 2; ++i)
        {
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_atomic_number)[i] = 14;
            f.span(kAtom_x)[i] = i == 0 ? .5 : 16.5 - distance;
            f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 4;
        }
        launch(term, f, true, true);
        EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), distance == 2 ? 2 : 0);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], distance == 2 ? 3 : 0);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], distance == 2 ? -3 : 0);
        EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], distance == 2 ? 6 : 0);
    }
}

const std::string triple_header = "#UF3 POT UNITS: metal\n3B Si Si Si 0 3 uk\n8 4 4 8 8 8\n"
                                  "0 0 0 0 8 8 8 8\n0 0 0 0 4 4 4 4\n0 0 0 0 4 4 4 4\n4 4 4\n";

TEST(UF3, LaunchDifferentiatesOneTensorCoefficientForIndependentRequests)
{
    std::string text = pair_text;
    text.replace(text.find("8 0 0 0"), 1, "0");
    text += triple_header + "120 ";
    for (int i = 1; i < 64; ++i)
    {
        text += "0 ";
    }
    UF3 term(text + "\n#\n", {{14, "Si"}});
    // Only the right-angle centre sees both legs. C000 multiplies
    // (1-a/4)^3 (1-b/4)^3 (1-c/8)^3; dE/dc=-3E/(8-c).
    const double c = std::sqrt(18.);
    const double energy = 120 * std::pow(.25, 6) * std::pow(1 - c / 8, 3);
    const double shear = -9 * energy / ((8 - c) * c);
    for (bool forces : {true, false})
    {
        for (bool stress : {true, false})
        {
            cpu::Frame f(3);
            f.box = cpu::Box::cubic(16);
            for (int i = 0; i < 3; ++i)
            {
                f.span(kAtom_tag)[i] = i + 1;
                f.span(kAtom_atomic_number)[i] = 14;
                f.span(kAtom_x)[i] = i == 1 ? 8 : 5;
                f.span(kAtom_y)[i] = i == 2 ? 8 : 5;
                f.span(kAtom_z)[i] = 5;
            }
            launch(term, f, forces, stress);
            EXPECT_NEAR(f.meta.get(kEnergyPair), energy, 1e-15);
            EXPECT_NEAR(f.span(kAtom_fx)[0], forces ? -3 * energy : 0, 1e-15);
            EXPECT_NEAR(f.span(kAtom_fy)[1], forces ? shear : 0, 1e-15);
            EXPECT_NEAR(f.meta.get(kStress)[3], stress ? 3 * shear : 0, 1e-15);
            EXPECT_DOUBLE_EQ(f.meta.get(kStress)[2], 0);
        }
    }
}

TEST(UF3, LaunchCountsUnorderedTriplesBeyondResidentBatch)
{
    // Partition of unity for a constant control net on the active spans.
    constexpr int n = 70;
    const std::string knots = "0 0 0 0 1 2 3 4 4 4 4\n";
    std::string text = "#UF3 POT UNITS: metal\n2B Si Si 0 3 uk\n4 11\n" + knots +
                       "7\n0 0 0 0 0 0 0\n#\n"
                       "#UF3 POT UNITS: metal\n3B Si Si Si 0 3 uk\n8 4 4 11 11 11\n0 0 0 0 2 4 6 8 8 8 8\n" +
                       knots + knots + "7 7 7\n";
    for (int i = 0; i < 7; ++i)
    {
        for (int j = 0; j < 7; ++j)
        {
            text += i < 4 && j < 4 ? "1 1 1 1 0 0 0\n" : "0 0 0 0 0 0 0\n";
        }
    }
    UF3 term(text + "#\n", {{14, "Si"}});
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(16);
    for (int i = 0; i < n; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_atomic_number)[i] = 14;
        f.span(kAtom_x)[i] = 5 + .01 * i;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 5;
    }
    launch(term, f, false, false);
    EXPECT_NEAR(f.meta.get(kEnergy), n * (n - 1) * (n - 2) / 2., 1e-8);
}
} // namespace
