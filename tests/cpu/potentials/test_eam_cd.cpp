/// @file tests/cpu/potentials/test_eam_cd.cpp
/// @brief One-site concentration-dependent EAM on explicit periodic images.
#include "../neighbor/periodic_neighbor_fixture.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/eam.h"
#include "support/data_path.h"
#include <algorithm>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>

namespace
{
using namespace ATV;
using cpu::EAM;

void launch(EAM& term, cpu::Frame& frame, bool forces, bool stress)
{
    const double cutoff = term.neighbor_cutoff();
    test::PeriodicNeighborFixture fixture(frame, cutoff + .3, term.declare_ghosts());
    auto& ctx = fixture.context;
    ctx.units = units::from_style("metal");
    cpu::NeighborList<> list{cutoff, .3, 1, 0, true};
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

TEST(EAM, LaunchConcentrationDimerAcrossBoxForIndependentRequests)
{
    std::ifstream file(atv_test::data_path("synthetic.cdeam"));
    ASSERT_TRUE(file);
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    EAM term(text, {{26, "Fe"}, {24, "Cr"}}, "cdeam");
    // LAMMPS 22 Jul 2025 update 4, units metal, pair_style eam/cd,
    // pair_coeff * * synthetic.cdeam Fe Cr, neighbor 0.3 bin, run 0 on this cell.
    // pe = evdwl, f[1][x], pressure NULL pair xx * volume / 1.6021765e6.
    constexpr double energy = 0.05736140724089467;
    constexpr double fx = 0.18390275282524943;
    constexpr double xx = 0.4597568820631235;
    for (bool forces : {true, false})
    {
        for (bool stress : {true, false})
        {
            cpu::Frame f(3);
            f.box = cpu::Box::cubic(16);
            for (int i = 0; i < 3; ++i)
            {
                f.span(kAtom_tag)[i] = i + 1;
                f.span(kAtom_atomic_number)[i] = i == 1 ? 24 : 26;
                f.span(kAtom_x)[i] = std::array{1., 14.5, 8.}[i];
                f.span(kAtom_y)[i] = i == 2 ? 10 : 2;
                f.span(kAtom_z)[i] = i == 2 ? 11 : 3;
            }
            launch(term, f, forces, stress);
            EXPECT_NEAR(f.meta.get(kEnergy), energy, 1e-8 * std::abs(energy));
            EXPECT_DOUBLE_EQ(f.meta.get(kEnergyPair), f.meta.get(kEnergy));
            EXPECT_NEAR(f.span(kAtom_fx)[0], forces ? fx : 0, forces ? 1e-8 * std::abs(fx) : 0);
            EXPECT_NEAR(f.span(kAtom_fx)[1], forces ? -fx : 0, forces ? 1e-8 * std::abs(fx) : 0);
            EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 0);
            EXPECT_NEAR(f.meta.get(kStress)[0], stress ? xx : 0, stress ? 1e-8 * std::abs(xx) : 0);
            for (int k = 1; k < 6; ++k)
            {
                EXPECT_EQ(f.meta.get(kStress)[k], 0);
            }
        }
    }
}

TEST(EAM, LaunchConcentrationExtendsEmbeddingLinearlyInsideStrictCutoff)
{
    // Pure A has f = 4 + r, F = 2 rho + 1 up to rho = 3, phi = 0.
    // The endpoint tangent gives E = 2 [7 + 2 (4 + r - 3)] = 18 + 4r.
    // LAMMPS 22 Jul 2025 update 4 eam/cd on this table (padded comments),
    // run 0, gives pe = 14 at all three separations but fx = +/-4. Pin the
    // conservative continuation analytically. At r_c only F(0) remains.
    EAM term("a\nb\nc\n2 A B\n4 1 4 1 3\n26 56 3 bcc\n1 3 5 7\n4 5 6 7\n"
             "24 52 3 bcc\n0 0 0 0\n1 1 1 1\n0 0 0 0\n0 0 0 0\n0 0 0 0\n# h\n0 1",
             {{26, "A"}, {24, "B"}}, "cdeam");
    for (double r : {2.25, 2.5, 2.75, 3.0})
    {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(16);
        for (int i = 0; i < 2; ++i)
        {
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_atomic_number)[i] = 26;
            f.span(kAtom_x)[i] = 5 + r * i;
            f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 6;
        }
        launch(term, f, true, true);
        EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), r < 3 ? 18 + 4 * r : 2);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], r < 3 ? 4 : 0);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], r < 3 ? -4 : 0);
    }
}

TEST(EAM, LaunchConcentrationClampsRadialTablesBeforeDividingByDistance)
{
    // F(rho) = rho, f = min(r,3). For AA the pair term vanishes. For AB,
    // h(x) = x gives weight 1/2 and r*phi = 2f, so E = 2f + f/r.
    EAM term("a\nb\nc\n2 A B\n5 1 4 1 4\n26 56 3 bcc\n0 1 2 3 4\n0 1 2 3\n"
             "24 52 3 bcc\n0 1 2 3 4\n0 1 2 3\n0 0 0 0\n0 2 4 6\n0 0 0 0\n# h\n1 0 1",
             {{26, "A"}, {24, "B"}}, "cdeam");
    for (bool mixed : {false, true})
    {
        for (double r : {2.75, 3., 3.25, 3.5, 3.75})
        {
            cpu::Frame f(2);
            f.box = cpu::Box::cubic(16);
            for (int i = 0; i < 2; ++i)
            {
                f.span(kAtom_tag)[i] = i + 1;
                f.span(kAtom_atomic_number)[i] = mixed && i == 1 ? 24 : 26;
                f.span(kAtom_x)[i] = 5 + r * i;
                f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 6;
            }
            launch(term, f, true, true);
            const double density = std::min(r, 3.);
            const double pair = mixed ? density / r : 0;
            const double fx = r <= 3 ? 2 : -pair / r;
            EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 2 * density + pair);
            EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], fx);
            EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], -fx);
            EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], -r * fx);
        }
    }
}

TEST(EAM, LaunchConcentrationExcludesConstantWeightBondsFromBothSiteDerivatives)
{
    // A'--A--B, phi_AB = 1, h(x) = x. B sees zero density at r_AB = 4,
    // so changing A's B fraction by moving A' cannot affect the unit weight.
    // E = 1 eV, independent of all three positions locally, including across a face.
    EAM term("a\nb\nc\n2 A B\n4 1 7 1 4.5\n26 56 3 bcc\n0 0 0 0\n2 1 0 0 0 0 0\n"
             "24 52 3 bcc\n0 0 0 0\n1 1 1 1 1 1 1\n0 0 0 0 0 0 0\n0 1 2 3 4 5 6\n0 0 0 0 0 0 0\n# h\n1 0 1",
             {{26, "A"}, {24, "B"}}, "cdeam");
    for (double origin : {5., 13.})
    {
        cpu::Frame f(3);
        f.box = cpu::Box::cubic(16);
        for (int i = 0; i < 3; ++i)
        {
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_atomic_number)[i] = i == 2 ? 24 : 26;
            f.span(kAtom_x)[i] = origin + std::array{0., 1., 5.}[i];
            f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 6;
        }
        launch(term, f, true, true);
        EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 1);
        EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], 0);
        for (int i = 0; i < 3; ++i)
            EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[i], 0);
    }
}
} // namespace
