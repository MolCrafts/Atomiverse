/// @file tests/cpu/semiempirical/test_gfn2_pairs.cpp
/// @brief Molecular GFN2 owner rows before any SCC step.
#include "../../../src/cpu/semiempirical/gfn2_pairs.h"

#include <array>
#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using cpu::semiempirical::basis_data::Gfn2ElementRow;
using cpu::semiempirical::internal::Gfn2Pairs;
using cpu::semiempirical::internal::Gfn2Position;

namespace
{
using Point = std::array<double, 3>;

TEST(Gfn2Pairs, CoordinationCountsEachOwnerOnceAtContact)
{
    auto frame = atv_test::semiempirical::make_h2(2.);
    frame.box = cpu::Box::cubic(3.);
    cpu::FramePairs snapshot(frame, 4., cpu::NeighborListMode::Full);
    const auto ctx = snapshot.context();
    ASSERT_GT(ctx.runtime.md.full_pair_list->total_pairs, 2);
    // Choose radii such that 4/3 (Ri + Rj) = r = 2 Bohr. The two
    // logistic factors then have arguments 0 and 20, respectively.
    Gfn2ElementRow atom;
    atom.rcov = .75 * units::kBohrInAngstrom;
    const Gfn2ElementRow* elements[]{&atom, &atom};
    const Point xyz[]{{}, {1.2, 1.6, 0.}};
    std::array<int, 2> partners{};
    std::array<int, 2> seen{};
    std::array<double, 2> cn{};
    const Gfn2Pairs pairs(xyz, elements, partners);
    const Gfn2Position input[]{{}, {{1.2, 1.6, 0.}}};
    pairs.coordination(ctx, seen, input, frame.box, 1., 1., cn);
    EXPECT_EQ(partners, (std::array{1, 0}));
    const double b = 1. / (1. + std::exp(-20.));
    EXPECT_NEAR(cn[0], .5 * b, 1.e-15);
    EXPECT_EQ(cn[1], cn[0]);

    // At contact the two radial derivatives are -10/(4r) and
    // -20 b(1-b) per Bohr. The sum of energy slopes is 3 Eh.
    const std::array slopes{4., -1.};
    const double radial = -3. * b * (1.25 + 10. * (1. - b));
    std::array<Point, 2> gradient{};
    pairs.add_gradient(slopes, gradient);
    EXPECT_NEAR(gradient[1][0], .6 * radial, 1.e-14);
    EXPECT_NEAR(gradient[1][1], .8 * radial, 1.e-14);
    EXPECT_EQ(gradient[1][2], 0.);
    for (int d = 0; d < 3; ++d)
        EXPECT_EQ(gradient[0][d], -gradient[1][d]);
}

TEST(Gfn2Pairs, CoordinationPacksLowerPartnersInProviderOrderOnEveryLaunch)
{
    auto frame = atv_test::semiempirical::make_water();
    frame.box = cpu::Box{};
    cpu::FramePairs snapshot(frame, 2., cpu::NeighborListMode::Full);
    const auto ctx = snapshot.context();
    auto rows = *ctx.runtime.md.full_pair_list;
    ctx.runtime.md.full_pair_list = &rows;
    rows.ilist = {2, 0, 1};
    rows.firstneigh = {0, 2, 4};
    rows.neighbors = {1, 2, 2, 0, 1, 0};
    const auto* h = &cpu::semiempirical::basis_data::kGfn2Elements[0];
    const Gfn2ElementRow* elements[]{h, h, h};
    const Point xyz[]{{}, {1., 0., 0.}, {0., 1., 0.}};
    const Gfn2Position input[]{{}, {{1., 0., 0.}}, {{0., 1., 0.}}};
    std::array<int, 6> partners{};
    std::array<int, 3> seen{};
    std::array<double, 3> cn{};
    const Gfn2Pairs pairs(xyz, elements, partners);
    const auto refresh = [&] { pairs.coordination(ctx, seen, input, frame.box, 1., 1., cn); };
    refresh();
    // Row i starts with its i distinct lower owners, even with a higher owner first.
    EXPECT_EQ(partners[2], 0);
    EXPECT_EQ(partners[4], 1);
    EXPECT_EQ(partners[5], 0);
    std::swap(rows.neighbors[4], rows.neighbors[5]);
    refresh();
    EXPECT_EQ(partners[4], 0);
    EXPECT_EQ(partners[5], 1);
    // A redundant image cannot replace the missing upper owner in row one.
    rows.neighbors[2] = 0;
    EXPECT_THROW(refresh(), std::runtime_error);
    ctx.runtime.md.full_pair_list = nullptr;
    EXPECT_THROW(refresh(), std::runtime_error);
}

TEST(Gfn2Pairs, CoordinationRequiresListedPartnersAndPhysicalCoverage)
{
    auto frame = atv_test::semiempirical::make_h2(.1);
    frame.box = cpu::Box{};
    cpu::NeighborList<> list(.1, .03);
    cpu::FramePairs snapshot(frame, list);
    const auto ctx = snapshot.context();
    auto rows = *ctx.runtime.md.full_pair_list;
    ctx.runtime.md.full_pair_list = &rows;
    const auto* h = &cpu::semiempirical::basis_data::kGfn2Elements[0];
    const Gfn2ElementRow* elements[]{h, h};
    const Point xyz[]{{}, {units::kAngstromInBohr, 0., 0.}};
    std::array<int, 2> partners{};
    std::array<int, 2> seen{};
    std::array<double, 2> cn{};
    const Gfn2Pairs pairs(xyz, elements, partners);
    const units::Conversion nm_to_angstrom(units::PhysicalUnits::from_style("nano").length(),
                                           units::PhysicalUnits::from_style("electronic").length());
    const Gfn2Position input[]{{{14., 0., 0.}}, {{15., 0., 0.}}};
    EXPECT_NO_THROW(pairs.coordination(ctx, seen, input, frame.box, nm_to_angstrom.scale(), 1., cn));
    rows.cutoff = std::nextafter(.1, 0.);
    EXPECT_THROW(pairs.coordination(ctx, seen, input, frame.box, nm_to_angstrom.scale(), 1., cn), std::runtime_error);
    // Binary64 0.15 nm is just below 1.5 Å, though multiplying by
    // ten and rounding to binary64 gives exactly 1.5 Å.
    const Gfn2Position longer[]{{}, {{1.5, 0., 0.}}};
    rows.cutoff = .15;
    EXPECT_THROW(pairs.coordination(ctx, seen, longer, frame.box, nm_to_angstrom.scale(), 1., cn), std::runtime_error);
    rows.cutoff = std::nextafter(.15, 1.);
    EXPECT_NO_THROW(pairs.coordination(ctx, seen, longer, frame.box, nm_to_angstrom.scale(), 1., cn));
    // The same unit ratio applies when the coordinates are in nm.
    const Gfn2Position reverse[]{{}, {{.125, 0., 0.}}};
    rows.cutoff = 1.25;
    EXPECT_NO_THROW(pairs.coordination(ctx, seen, reverse, frame.box, 1., nm_to_angstrom.scale(), cn));
    rows.cutoff = std::nextafter(1.25, 0.);
    EXPECT_THROW(pairs.coordination(ctx, seen, reverse, frame.box, 1., nm_to_angstrom.scale(), cn), std::runtime_error);
    // Binary64 0.1 nm exceeds 1 Å even though the rounded product is 1.
    const Gfn2Position beyond[]{{}, {{.1, 0., 0.}}};
    rows.cutoff = 1.;
    EXPECT_THROW(pairs.coordination(ctx, seen, beyond, frame.box, 1., nm_to_angstrom.scale(), cn), std::runtime_error);
    rows.cutoff = .1;
    rows.numneigh[0] = 0;
    EXPECT_THROW(pairs.coordination(ctx, seen, input, frame.box, nm_to_angstrom.scale(), 1., cn), std::runtime_error);
}
} // namespace
