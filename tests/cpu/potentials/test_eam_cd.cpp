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

TEST(EAM, LaunchConcentrationWeightsMixedPeriodicSitesBySpecies)
{
    std::ifstream file(atv_test::data_path("synthetic.cdeam"));
    ASSERT_TRUE(file);
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    EAM term(text, {{26, "Fe"}, {24, "Cr"}}, "cdeam");
    constexpr double xyz[5][3] = {
        {1.1, 7.1, 8.2}, {4.25, 7.84, 8.82}, {14.64, 6.31, 8.58}, {1.42, 9.42, 9.61}, {1.92, 7.62, 5.68}};
    // LAMMPS 22 Jul 2025 update 4, metal, periodic 16 A cube, pair_style eam/cd,
    // pair_coeff * * synthetic.cdeam Fe Cr, neighbor 0.3 bin, run 0 for each decoration.
    // pe = evdwl, gather_atoms('f') by ID, pressure NULL pair * volume / 1.6021765e6.
    struct Reference
    {
        int species[5];
        double energy;
        double forces[5][3];
        double stress[6];
    };
    constexpr Reference cases[] = {
        {{26, 24, 24, 26, 24},
         -1.159003934821261,
         {{0.15757648165941499, -0.11514207879617674, -0.028005940090884557},
          {-0.3098025709265595, 0.05387521350839229, -0.1288432535012412},
          {0.10983215878732872, 0.14624747509121577, -0.050175250997668494},
          {0.056958032785436236, -0.13658792229482902, -0.15867215382672134},
          {-0.014564102305620486, 0.0516073124913977, 0.3656965984165156}},
         {-1.23978120243476, -0.36571602455432667, -1.24423257745518, -0.19145200506435456, -0.03332900959765325,
          -0.2336627250041653}},
        {{24, 26, 24, 26, 26},
         -1.2972894592927977,
         {{0.2757410581810656, 0.06730122755296838, 0.010176747611705918},
          {-0.39354757865778883, 0.034846793574216925, -0.1705191121423792},
          {0.08690705691651282, 0.1391805037823844, -0.03541511883028868},
          {0.028674709165441598, -0.27661288870004974, -0.2266860325577928},
          {0.0022247543947688103, 0.03528436379048007, 0.42244351591875473}},
         {-1.4424660272500045, -0.7075600033562293, -1.5033645607055346, -0.29219958562170484, -0.17614985829109941,
          -0.40444716636575945}},
    };
    for (const auto& ref : cases)
    {
        for (bool reverse : {false, true})
        {
            cpu::Frame f(5);
            f.box = cpu::Box::cubic(16);
            for (int i = 0; i < 5; ++i)
            {
                const int site = reverse ? 4 - i : i;
                f.span(kAtom_tag)[i] = site + 1;
                f.span(kAtom_atomic_number)[i] = ref.species[site];
                f.span(kAtom_type)[i] = static_cast<int>((ref.species[site] == 26) == reverse);
                f.span(kAtom_x)[i] = xyz[site][0];
                f.span(kAtom_y)[i] = xyz[site][1];
                f.span(kAtom_z)[i] = xyz[site][2];
            }
            launch(term, f, true, true);
            EXPECT_NEAR(f.meta.get(kEnergy), ref.energy, 1e-8 * std::abs(ref.energy));
            EXPECT_DOUBLE_EQ(f.meta.get(kEnergyPair), f.meta.get(kEnergy));
            for (int i = 0; i < 5; ++i)
            {
                const auto& force = ref.forces[f.span(kAtom_tag)[i] - 1];
                EXPECT_NEAR(f.span(kAtom_fx)[i], force[0], 1e-8 * std::abs(force[0]));
                EXPECT_NEAR(f.span(kAtom_fy)[i], force[1], 1e-8 * std::abs(force[1]));
                EXPECT_NEAR(f.span(kAtom_fz)[i], force[2], 1e-8 * std::abs(force[2]));
            }
            for (int k = 0; k < 6; ++k)
                EXPECT_NEAR(f.meta.get(kStress)[k], ref.stress[k], 1e-8 * std::abs(ref.stress[k]));
        }
    }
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
