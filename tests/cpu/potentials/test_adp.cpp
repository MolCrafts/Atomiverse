#include "../neighbor/periodic_neighbor_fixture.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/adp.h"
#include "force_determinism_helpers.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
using cpu::ADP;

// F = rho, f = r, z = 2r, u = 1 and w = 1/2. For one dimer
// the two sites contribute 2r + r^2 + r^4/6 in addition to phi = 2.
const std::string table = "UNITS: metal\ncomment\ncomment\n1 A\n4 1 4 1 4\n13 27 4 fcc\n"
                          "0 1 2 3\n0 1 2 3\n0 2 4 6\n1 1 1 1\n.5 .5 .5 .5\n";

void launch(ADP& term, cpu::Frame& frame, bool forces = true, bool stress = true)
{
    const double cutoff = term.neighbor_cutoff();
    test::PeriodicNeighborFixture fixture(frame, cutoff + .3, term.declare_ghosts());
    auto& ctx = fixture.context;
    ctx.units = units::from_style("metal");
    cpu::NeighborList<> list{cutoff, .3, 1, 0, true};
    list.configure_lists(false, true);
    list.build({ctx, frame});
    list.launch({ctx, frame, 0, 0});
    term.build({ctx, frame});
    term.launch({ctx, frame, 0, 0, forces, stress});
    ctx.md.chunk_forces->flush();
    if (forces)
    {
        ctx.md.comm->reverse_comm({ctx, frame, 0, 0});
    }
    term.destroy({ctx, frame});
    list.destroy({ctx, frame});
}

TEST(ADP, ConstructorRejectsIncorrectFormatOrMapping)
{
    EXPECT_THROW(ADP(table + "0", {{13, "A"}}), std::invalid_argument);
    EXPECT_THROW(ADP(table.substr(0, table.size() - 3), {{13, "A"}}), std::invalid_argument);
    EXPECT_THROW(ADP(table, {{13, "A"}, {29, "A"}}), std::invalid_argument);
    EXPECT_THROW(ADP(table, {{13, "B"}}), std::invalid_argument);
    EXPECT_THROW(ADP(table, {}), std::invalid_argument);
    EXPECT_THROW(ADP(std::string(table).replace(7, 5, "real"), {{13, "A"}}), std::invalid_argument);
    EXPECT_THROW(ADP(std::string(table).replace(table.find("4 1"), 3, "4 0"), {{13, "A"}}), std::invalid_argument);
    EXPECT_THROW(ADP(std::string(table).replace(table.find(".5"), 2, "nan"), {{13, "A"}}), std::invalid_argument);
}

TEST(ADP, LaunchDifferentiatesPeriodicImagesForIndependentRequests)
{
    ADP term(table, {{13, "A"}});
    constexpr double slope = 2 + 4 + 16. / 3;
    for (bool forces : {true, false})
    {
        for (bool stress : {true, false})
        {
            cpu::Frame f(2);
            f.box = cpu::Box::cubic(12);
            for (int i = 0; i < 2; ++i)
            {
                f.span(kAtom_tag)[i] = i + 1;
                f.span(kAtom_atomic_number)[i] = 13;
                f.span(kAtom_x)[i] = i ? 11 : 1;
                f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 6;
            }
            launch(term, f, forces, stress);
            EXPECT_NEAR(f.meta.get(kEnergy), 10 + 16. / 6, 1e-13);
            EXPECT_DOUBLE_EQ(f.meta.get(kEnergyPair), f.meta.get(kEnergy));
            EXPECT_NEAR(f.span(kAtom_fx)[0], forces ? -slope : 0, 1e-13);
            EXPECT_NEAR(f.span(kAtom_fx)[1], forces ? slope : 0, 1e-13);
            EXPECT_NEAR(f.meta.get(kStress)[0], stress ? -2 * slope : 0, 1e-13);
            for (int k = 1; k < 6; ++k)
            {
                EXPECT_EQ(f.meta.get(kStress)[k], 0);
            }
        }
    }
}

TEST(ADP, LaunchContinuesFirstEmbeddingIntervalForNegativeDensity)
{
    // F = 2 rho, f = -r, other channels zero. The dimer has E = -4r.
    ADP term("a\nb\nc\n1 A\n4 1 4 1 4\n13 27 4 fcc\n0 2 4 6\n0 -1 -2 -3\n0 0 0 0\n0 0 0 0\n0 0 0 0", {{13, "A"}});
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_atomic_number)[i] = 13;
        f.span(kAtom_x)[i] = 5 + 1.5 * i;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 6;
    }
    launch(term, f);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), -6);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], -4);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 4);
}

TEST(ADP, LaunchUsesEndpointValueAndSlopeUntilStrictCutoff)
{
    // 2048 isolated dimers span two ForcePass chunks with two threads.
    ADP term(table, {{13, "A"}});
    for (double r : {3.5, 4.0})
    {
        constexpr int n = 4096;
        cpu::Frame f(n);
        f.box = cpu::Box::cubic(160);
        for (int i = 0; i < n; ++i)
        {
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_atomic_number)[i] = 13;
            f.span(kAtom_x)[i] = 3 + 10 * ((i / 2) % 16) + r * (i % 2);
            f.span(kAtom_y)[i] = 4 + 10 * ((i / 32) % 16);
            const int layer = i / 512;
            f.span(kAtom_z)[i] = 4 + 10 * layer;
        }
        launch(term, f);
        const double energy = r < 4 ? 6 + 6 / r + r * r + r * r * r * r / 6 : 0;
        const double slope = r < 4 ? 2 + (2 - 6 / r) / r + 2 * r + 2 * r * r * r / 3 : 0;
        EXPECT_NEAR(f.meta.get(kEnergy), n * 0.5 * energy, 1e-8);
        for (int i = 0; i < n; ++i)
        {
            EXPECT_NEAR(f.span(kAtom_fx)[i], i % 2 ? -slope : slope, 1e-12);
        }
    }
}

TEST(ADP, LaunchDifferentiatesEveryNeighborOfDenseRows)
{
    // u = 1 alone gives mu_i = N (x_i - mean(x)) and F_i = -N mu_i.
    ADP term("a\nb\nc\n1 A\n4 1 4 1 4\n13 27 4 fcc\n0 0 0 0\n0 0 0 0\n0 0 0 0\n1 1 1 1\n0 0 0 0", {{13, "A"}});
    constexpr int n = 110;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(12);
    for (int i = 0; i < n; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_atomic_number)[i] = 13;
        f.span(kAtom_x)[i] = 4 + i / 64.;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 6;
    }
    launch(term, f);
    for (int i = 0; i < n; ++i)
    {
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[i], -n * n * (i - (n - 1) * .5) / 64.);
    }
}

TEST(ADP, LaunchReproducesForceChunksAtFixedTeamSize)
{
    auto frame = atv_test::potentials::jittered_chain(4096, 3.0, 48.0);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 13;
    }
    const ADP term(table, {{13, "A"}});
    test::PeriodicNeighborFixture fixture(frame, 4.3, term.declare_ghosts());
    auto& ctx = fixture.context;
    ctx.units = units::from_style("metal");
    cpu::NeighborList<> list{4., .3, 1, 0, true};
    list.configure_lists(false, true);
    list.build({ctx, frame});
    list.launch({ctx, frame, 0, 0});
    atv_test::potentials::expect_launch_bit_reproducible([] { return ADP(table, {{13, "A"}}); }, frame, ctx);
    list.destroy({ctx, frame});
}
} // namespace
