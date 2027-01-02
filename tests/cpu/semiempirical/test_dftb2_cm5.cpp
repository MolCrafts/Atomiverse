/// @file tests/cpu/semiempirical/test_dftb2_cm5.cpp
#include "../../../src/cpu/semiempirical/dftb2_cm5.h"
#include "../../../src/cpu/semiempirical/dftb_molecular_rows.h"

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <numeric>

namespace
{
using ATV::cpu::Frame;
using ATV::cpu::semiempirical::internal::MolecularRows;
using ATV::cpu::semiempirical::internal::dftb2::cm5_charges;

TEST(Dftb2Cm5, RunThroughDriverNodeProtectsRowsAndClearsResultsBeforeLaunch)
{
    using namespace ATV::cpu;
    using namespace ATV::cpu::semiempirical;
    struct Method : DFTB2
    {
        Method() : DFTB2(DftbSkSet::MioSketch, DftbBoundary::cluster)
        {
            mutable_charges_() = {0.};
            mutable_scc_iterations_() = 1;
        }
    } method;
    struct List : NeighborList<>
    {
        using NeighborList<>::NeighborList;
        void forbid_row_reordering() override { protected_rows = true; }
        bool protected_rows = false;
    } list(5., .1);

    Evaluate driver;
    driver.set_units("metal");
    driver.set_neighbor_ref(list);
    driver.set_evaluator_ref(static_cast<DriverNode&>(method));
    Frame frame(1);
    ATV::units::annotate(frame, "real");
    EXPECT_THROW(driver.run(frame), std::invalid_argument);
    EXPECT_TRUE(list.protected_rows);
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_EQ(method.last_scc_iterations(), 0);
}

TEST(Dftb2Cm5, Cm5ChargesAtCovalentContact)
{
    // Marenich et al., doi:10.1021/ct200866d. At the sum of the
    // covalent radii [Å], the bond order is one for each fitted or elemental pair.
    struct Pair
    {
        int a, b;
        double distance, transfer;
    };
    constexpr Pair pairs[]{{1, 6, 1.07, .0502},  {1, 7, 1.03, .1747},  {1, 8, .96, .1671},
                           {6, 7, 1.46, .0556},  {6, 8, 1.39, .0234},  {7, 8, 1.35, -.0346},
                           {1, 15, 1.41, .0812}, {1, 16, 1.36, .0621}, {15, 16, 2.13, -.0191}};
    Frame frame(2);
    constexpr std::array gross{.25, .75};
    std::array<double, 2> q{};
    for (const auto& [a, b, distance, transfer] : pairs)
    {
        frame.span(ATV::kAtom_y)[1] = distance;
        const MolecularRows rows(true, frame, nullptr);
        cm5_charges(frame, std::array{a, b}, gross, q, *rows.list());
        EXPECT_NEAR(q[0], .25 + transfer, 1e-5);
        EXPECT_NEAR(q[1], .75 - transfer, 1e-5);
        EXPECT_NEAR(q[0] + q[1], 1., 1e-9);
        cm5_charges(frame, std::array{b, a}, gross, q, *rows.list());
        EXPECT_NEAR(q[0], .25 - transfer, 1e-5);
        EXPECT_NEAR(q[1], .75 + transfer, 1e-5);
    }
}

TEST(Dftb2Cm5, Cm5ChargesSumTransfersWithoutChangingLikePairs)
{
    // Two equal O-H bonds with bond order 1/2. H-H contributes zero.
    Frame frame(3);
    const double r = .96 + std::numbers::ln2 / 2.474;
    frame.span(ATV::kAtom_x)[1] = r;
    frame.span(ATV::kAtom_z)[2] = -r;
    std::array<double, 3> q{};
    const MolecularRows rows(true, frame, nullptr);
    cm5_charges(frame, std::array{8, 1, 1}, std::array{-.5, .3, .2}, q, *rows.list());
    EXPECT_NEAR(q[0], -.6671, 1e-5);
    EXPECT_NEAR(q[1], .38355, 1e-5);
    EXPECT_NEAR(q[2], .28355, 1e-5);
    EXPECT_NEAR(q[0] + q[1] + q[2], 0., 1e-9);
}

// DFTB+ 26.1 (parser 12), isolated singlets at 0 K, H=s, C/N/O=p.
// Atomic SCC, tolerance 1e-11 e, 300 iterations maximum, Analysis { CM5 {} }.
// After get_energy(), get_gross_charges() and get_cm5_charges() give net
// charges [e] in input order. Each pair below is (mio-1-1, 3ob-3-1).
// Coordinates [Å] passed to set_geometry in bohr (1 Å = 1.8897261245650618 bohr).
TEST(Dftb2Cm5, Cm5ChargesMatchMolecularReferences)
{
    struct Atom
    {
        int number;
        double x, y, z;
        std::array<double, 2> gross, cm5;
    };
    constexpr Atom water[]{
        {8, 0, 0, 0, {-0.5874493564507552, -0.6054368811854534}, {-0.9211921025190504, -0.9391796272537485}},
        {1, 0.757, 0, 0.586, {0.2943597307457251, 0.3034008253730748}, {0.46257491394653805, 0.47161600857388775}},
        {1, -0.742, 0.062, 0.612, {0.2930896257050295, 0.3020360558123776}, {0.4586171885725117, 0.4675636186798598}},
    };
    constexpr Atom formamide[]{
        {6, 0, 0, 0, {0.4167475642844968, 0.4542494958892691}, {0.4703590416564288, 0.507860973261201}},
        {8, 1.22, 0.03, -0.02, {-0.493728649698572, -0.5193232178202534}, {-0.5421865595502245, -0.5677811276719059}},
        {7,
         -0.67,
         1.17,
         0.04,
         {-0.33897549054407783, -0.37175980778355133},
         {-0.7934373877690957, -0.8262217050085692}},
        {1,
         -0.54,
         -0.96,
         0.05,
         {0.010154312770071172, 0.004984284078712986},
         {0.07996470049575474, 0.07479467180439656}},
        {1, -1.68, 1.16, -0.05, {0.18753935554768297, 0.1987868188199602}, {0.37461404351080013, 0.38586150678307735}},
        {1, -0.18, 2.05, 0.1, {0.2182629076403968, 0.23306242681586553}, {0.4106861616563345, 0.4254856808318032}},
    };
    constexpr Atom ammonium[]{
        {7, 0, 0, 0, {-0.051634222911555616, -0.11292654870050378}, {-0.7406556958322327, -0.8019480216211808}},
        {1, 0.62, 0.59, 0.58, {0.26279441759675504, 0.27815210721446504}, {0.4358270685633338, 0.4511847581810438}},
        {1, 0.58, -0.64, -0.57, {0.26112825301112963, 0.27619935239167204}, {0.43374753586837383, 0.44881863524891624}},
        {1, -0.56, 0.62, -0.63, {0.2646821065099052, 0.2800299988122972}, {0.4324462421118259, 0.4477941344142179}},
        {1, -0.61, -0.58, 0.59, {0.26302944579376475, 0.27854509028206875}, {0.438634849288698, 0.454150493777002}},
    };

    const auto check = []<std::size_t N>(const Atom(&atoms)[N], double total) {
        SCOPED_TRACE(N);
        Frame frame(N);
        std::array<int, N> species{};
        for (std::size_t i = 0; i < N; ++i)
        {
            species[i] = atoms[i].number;
            frame.span(ATV::kAtom_x)[i] = atoms[i].x;
            frame.span(ATV::kAtom_y)[i] = atoms[i].y;
            frame.span(ATV::kAtom_z)[i] = atoms[i].z;
        }
        const MolecularRows rows(true, frame, nullptr);
        for (std::size_t set = 0; set < 2; ++set)
        {
            SCOPED_TRACE(set == 0 ? "mio-1-1" : "3ob-3-1");
            std::array<double, N> gross{};
            std::array<double, N> charges{};
            for (std::size_t i = 0; i < N; ++i)
                gross[i] = atoms[i].gross[set];
            cm5_charges(frame, species, gross, charges, *rows.list());
            for (std::size_t i = 0; i < N; ++i)
                EXPECT_NEAR(charges[i], atoms[i].cm5[set], 1e-5) << "atom " << i;
            EXPECT_NEAR(std::accumulate(charges.begin(), charges.end(), 0.), total, 1e-9);
        }
    };
    check(water, 0.);
    check(formamide, 0.);
    check(ammonium, 1.);
}

TEST(Dftb2Cm5, Cm5ChargesPreserveAnIsolatedIon)
{
    std::array<double, 1> q{};
    Frame frame(1);
    const MolecularRows rows(true, frame, nullptr);
    cm5_charges(frame, std::array{1}, std::array{1.}, q, *rows.list());
    EXPECT_EQ(q[0], 1.);
}
} // namespace
