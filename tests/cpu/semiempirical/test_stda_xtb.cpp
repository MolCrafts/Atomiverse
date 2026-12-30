#include "../../../src/cpu/semiempirical/stda_xtb_internal.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <iterator>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace ATV::cpu::semiempirical::internal::stda
{
namespace
{
struct Atom
{
    int number;
    double x, y, z;
};

Frame geometry(const std::vector<Atom>& atoms, double scale = units::kBohrInAngstrom)
{
    Frame frame(static_cast<int>(atoms.size()));
    for (std::size_t i = 0; i < atoms.size(); ++i)
    {
        const auto& a = atoms[i];
        frame.span(kAtom_atomic_number)[i] = a.number;
        frame.span(kAtom_x)[i] = a.x * scale;
        frame.span(kAtom_y)[i] = a.y * scale;
        frame.span(kAtom_z)[i] = a.z * scale;
    }
    return frame;
}
} // namespace

TEST(StdaXtb, SolveProjectedSinglets)
{
    // Grimme & Bannwarth (2016), parameter revisions 238db6c7 and 8d50f9f2.
    // PySCF 2.15.1 int1e_ovlp/kin/r in projected Stewart STO-4G/3G bases,
    // SciPy 1.18.1 eigh(gv), sqrtm and eigh(ev). Neutral closed shells in bohr,
    // 0 K, two minimal passes and one extended pass. Full four-index projector
    // contractions (inversion reduction for H2), 1e-4 Ha. Columns: molecule,
    // cutoff [eV], primary count, occupied, virtual, gap [eV], positive root
    // [eV], strength (NaN pads the last two columns to the pair count).
    const std::vector<Atom> molecules[] = {
        {{1, 0, 0, -.7}, {1, 0, 0, .7}},
        {{8, 0, 0, 0}, {1, 0, 1.43, 1.11}, {1, 0, -1.43, 1.11}},
        {{6, 0, 0, 0}, {8, 0, 0, 2.28}, {1, 1.77, 0, -1.11}, {1, -1.77, 0, -1.11}},
        {{7, 0, 0, .2}, {1, 1.75, 0, -.5}, {1, -.9, 1.47, -.54}, {1, -.89, -1.53, -.52}}};
    using Row = std::array<double, 8>;
    const auto data = atv_test::Reference::load<std::array<Row, 372>>("stda_xtb");
    for (int mol = 0; mol < std::ssize(molecules); ++mol)
    {
        for (double cutoff : {12., 18., 30.})
        {
            SCOPED_TRACE(::testing::Message() << mol << " at " << cutoff << " eV");
            std::vector<Row> rows;
            std::ranges::copy_if(data, std::back_inserter(rows),
                                 [&](const Row& r) { return r[0] == mol && r[1] == cutoff; });
            const auto roots = std::ranges::count_if(rows, [](const Row& r) { return std::isfinite(r[6]); });
            ASSERT_GT(roots, 0);
            const StdaXtb method(geometry(molecules[mol]), cutoff);
            const auto sticks = method.solve(static_cast<int>(roots));
            EXPECT_EQ(sticks.n_primary(), rows.front()[2]);
            ASSERT_EQ(sticks.pair_occ().size(), rows.size());
            ASSERT_EQ(sticks.pair_virt().size(), rows.size());
            ASSERT_EQ(sticks.gap_ev().size(), rows.size());
            auto virt = sticks.pair_virt();
            auto strength = sticks.oscillator_strength();
            ASSERT_EQ(std::ssize(sticks.energy_ev()), roots);
            ASSERT_EQ(std::ssize(sticks.residual_ha()), roots);
            ASSERT_EQ(std::ssize(strength), roots);
            if (mol == 0)
            {
                // Only the total intensity is invariant within the H2 degenerate doublet.
                ASSERT_GE(roots, 3);
                if (virt[1] > virt[2])
                    std::swap(virt[1], virt[2]);
                EXPECT_EQ(virt[1], 2);
                EXPECT_EQ(virt[2], 3);
                strength[1] += strength[2];
                rows[1][7] += rows[2][7];
            }
            for (std::size_t i = 0; i < rows.size(); ++i)
            {
                EXPECT_EQ(sticks.pair_occ()[i], rows[i][3]);
                EXPECT_EQ(virt[i], rows[i][4]);
                EXPECT_NEAR(sticks.gap_ev()[i], rows[i][5], 1e-6);
            }
            for (int i = 0; i < roots; ++i)
            {
                EXPECT_NEAR(sticks.energy_ev()[i], rows[i][6], 1e-6);
                EXPECT_LE(sticks.residual_ha()[i], 1e-9);
                if (mol != 0 || i != 2)
                {
                    EXPECT_NEAR(strength[i], rows[i][7], 1e-6);
                }
            }
            const char* error = roots == std::ssize(rows) ? "invalid number of states" : "insufficient positive roots";
            atv_test::semiempirical::expect_throw_has<std::invalid_argument>(
                [&] { (void)method.solve(static_cast<int>(roots) + 1); }, {error});
        }
    }
}

TEST(StdaXtb, SolveSkipsNegativeModes)
{
    // Same PySCF 2.15.1 setup, SciPy 1.18.1 eigh(evx), 12 eV. Stretched
    // formaldehyde has a -3.82210045 eV mode before its first positive root.
    const auto frame = geometry({{6, 0, 0, 0}, {8, .05, .33, 4}, {1, 1.77, 0, -1.11}, {1, -1.77, .05, -1.11}});
    const auto sticks = StdaXtb(frame, 12.).solve(1);
    EXPECT_NEAR(sticks.energy_ev().at(0), .48151607468855, 1e-6);
    EXPECT_NEAR(sticks.oscillator_strength().at(0), .069198540113126, 1e-6);
}

TEST(StdaXtb, SolvePreservesRotatedPiOrbitals)
{
    // The third root probes pairs between two independently degenerate pi spaces.
    for (auto atoms : {std::vector<Atom>{{1, 0, 0, -1.66}, {6, 0, 0, -.60}, {6, 0, 0, .60}, {1, 0, 0, 1.66}},
                       std::vector<Atom>{{8, 0, 0, -1.16}, {6, 0, 0, 0}, {8, 0, 0, 1.16}}})
    {
        const auto axial = StdaXtb(geometry(atoms, 1.), 12.).solve(3);
        for (auto& a : atoms)
        {
            a.x = a.z / 3;
            a.y = 2 * a.x;
            a.z = 2 * a.x;
        }
        const auto tilted = StdaXtb(geometry(atoms, 1.), 12.).solve(3);
        for (int i = 0; i < 3; ++i)
        {
            EXPECT_NEAR(tilted.energy_ev().at(i), axial.energy_ev().at(i), 1e-6);
            EXPECT_NEAR(tilted.oscillator_strength().at(i), axial.oscillator_strength().at(i), 1e-6);
        }
    }
}

TEST(StdaXtb, SolvePreservesTranslatedStrengths)
{
    auto frame = geometry({{8, 0, 0, 0}, {1, 0, 1.43, 1.11}, {1, 0, -1.43, 1.11}});
    const auto sticks = StdaXtb(frame, 18.).solve(3);
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_x)[i] += 4.;
        frame.span(kAtom_y)[i] -= 7.;
        frame.span(kAtom_z)[i] += 2.;
    }
    const auto moved = StdaXtb(frame, 18.).solve(3);
    for (int i = 0; i < 3; ++i)
        EXPECT_NEAR(moved.oscillator_strength().at(i), sticks.oscillator_strength().at(i), 1e-10);
}

TEST(StdaXtb, SolveExcludesHighEnergyDiffuseOrbitals)
{
    // All-trans C12H26 with tetrahedral angles, 1.53 A C-C and 1.09 A C-H.
    // The response window excludes shifted virtuals above 3 Ha.
    constexpr double x = std::numbers::sqrt2 / std::numbers::sqrt3;
    constexpr double y = 1. / std::numbers::sqrt3;
    std::vector<Atom> chain;
    chain.reserve(38);
    for (int i = 0; i < 12; ++i)
        chain.push_back({6, i * 1.53 * x, (i % 2) * 1.53 * y, 0});
    for (int i = 0; i < 12; ++i)
    {
        for (int sign : {-1, 1})
            chain.push_back({1, chain[i].x, chain[i].y + (i % 2 ? 1.09 : -1.09) * y, sign * 1.09 * x});
    }
    chain.push_back({1, -1.09 * x, 1.09 * y, 0});
    chain.push_back({1, chain[11].x + 1.09 * x, chain[11].y - 1.09 * y, 0});
    const auto sticks = StdaXtb(geometry(chain, 1.), 12.).solve(1);
    constexpr int occupied = (12 * 4 + 26) / 2;
    ASSERT_FALSE(sticks.pair_occ().empty());
    ASSERT_FALSE(sticks.pair_virt().empty());
    EXPECT_LT(std::ranges::max(sticks.pair_occ()), occupied);
    EXPECT_GE(std::ranges::min(sticks.pair_virt()), occupied);
    EXPECT_LE(sticks.residual_ha().at(0), 1e-9);
}

TEST(StdaXtb, ConstructorPreservesSelectionParameters)
{
    const auto frame = atv_test::semiempirical::make_h2();
    const StdaXtb standard(frame, 12.);
    EXPECT_DOUBLE_EQ(standard.energy_cutoff_ev(), 12.);
    EXPECT_EQ(standard.pt_threshold_ha(), 1e-4);
    const StdaXtb custom(frame, 18.5, 0.);
    EXPECT_DOUBLE_EQ(custom.energy_cutoff_ev(), 18.5);
    EXPECT_EQ(custom.pt_threshold_ha(), 0.);
}

TEST(StdaXtb, DampingHalvesAtOneTenthEv)
{
    EXPECT_NEAR(damping(0) * units::kHartreeInEv, .5, 1e-14);
    EXPECT_NEAR(damping(.1 * units::kEvInHartree) * units::kHartreeInEv, .25, 1e-14);
}

TEST(StdaXtb, PromoteExcludesThePromotedTermFromLowering)
{
    // E = .25 Ha. With d = (.2,.3,.4) only the second state clears
    // 1e-4 Ha. The third contributes |.001|²/(.4-.2+1e-10).
    const double primary[] = {.2};
    double lowering[] = {0.};
    double strong[] = {.01};
    double weak[] = {.001};
    EXPECT_TRUE(promote(.3, primary, strong, 1e-4, lowering));
    EXPECT_EQ(lowering[0], 0.);
    EXPECT_FALSE(promote(.4, primary, weak, 1e-4, lowering));
    EXPECT_NEAR(lowering[0], 1e-6 / (.2 + 1e-10), 1e-17);
}
} // namespace ATV::cpu::semiempirical::internal::stda
