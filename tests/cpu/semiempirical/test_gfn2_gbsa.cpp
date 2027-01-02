/// @file tests/cpu/semiempirical/test_gfn2_gbsa.cpp
/// @brief GFN2 solvent reaction energy and model validation.
#include "../../../src/cpu/semiempirical/gfn_born.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "cpu/semiempirical/gfn_gbsa_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

#include <gtest/gtest.h>

using namespace ATV;
using namespace ATV::cpu::semiempirical;

using atv_test::semiempirical::check_response;

namespace
{
// xtb 6.8.0 --gfn 2 --gbsa <solvent> --grad --etemp 0 --acc .0005
// --chrg 0 (H2O) or 1 (H3O+), XYZ in Angstrom below. Use "charges" at
// convergence to isolate Gsolv [Eh], including the 1 M gas/solution shift.
// At 1e-8 e convergence and eight printed decimals, use the 1e-4 eV limit.
template <std::size_t N>
auto check_solvent(std::string_view solvent, const std::array<double, N>& charges, double reference)
{
    constexpr std::array<std::array<double, 3>, 4> positions{
        {{0, 0, 0}, {.96, 0, 0}, {-.24, .93, 0}, {-.34, -.52, .81}}};
    cpu::Frame frame(N);
    std::array<int, N> numbers{};
    std::array<std::array<double, 3>, N> xyz{};
    for (std::size_t i = 0; i < N; ++i)
    {
        numbers[i] = i == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = positions[i][0];
        frame.span(kAtom_y)[i] = positions[i][1];
        frame.span(kAtom_z)[i] = positions[i][2];
        for (int d = 0; d < 3; ++d)
            xyz[i][d] = positions[i][d] * units::kAngstromInBohr;
    }
    cpu::NeighborList<> list(5., .01);
    cpu::FramePairs pairs(frame, list);
    cpu::semiempirical::internal::GfnBorn model(solvent, N);
    model.update(pairs.context(), numbers, xyz, true);
    std::array<double, N> shift{};
    EXPECT_NEAR(model.add_potential(charges, shift) * units::kHartreeInEv, reference * units::kHartreeInEv, 1e-4);
    std::array<std::array<double, 3>, N> gradient{};
    model.add_gradient(xyz, gradient);
    return std::pair{gradient[1][0], shift};
}

} // namespace

TEST(Gfn2Gbsa, AddPotentialIncludesWaterSurfaceAndHydrogenBonding)
{
    const auto water = check_solvent<3>("water", {-.66805341, .33403995, .33401346}, -.011769578267);
    // Same xtb 6.8.0 run at H(1) x = 0.959 and 0.961 Angstrom.
    check_response(water, {-.66810528, .33404290, .33406238}, {-.66800163, .33403718, .33396445}, -.011765352072,
                   -.011773811475);
    check_solvent<3>("acetone", {-.66391692, .33195604, .33196088}, -.011434669684);
}

TEST(Gfn2Gbsa, AddPotentialIncludesChargedReactionFieldOnHydronium)
{
    check_solvent<4>("water", {-.40240293, .45910940, .46286947, .48042406}, -.141531601090);
    const auto acetone = check_solvent<4>("acetone", {-.43264272, .46909550, .47283522, .49071199}, -.147008312558);
    // Same xtb 6.8.0 run at H(1) x = 0.959 and 0.961 Angstrom.
    check_response(acetone, {-.43257523, .46892475, .47288836, .49076213},
                   {-.43271036, .46926662, .47278199, .49066175}, -.147010590335, -.147006047132);
}

TEST(Gfn2Gbsa, ConstructorRejectsUnfittedSolvent)
{
    EXPECT_THROW(static_cast<void>(GBSA{"ethanol"}), std::invalid_argument);
}

TEST(Gfn2Gbsa, ConstructorKeepsOnlyFittedWaterRadii)
{
    const GBSA water{"water"};
    constexpr std::array fitted{1, 6, 7, 8, 9, 15, 16};
    ASSERT_EQ(water.radii.size(), fitted.size());
    for (int z : fitted)
        EXPECT_TRUE(water.radii.contains(z));

    for (int z : {3, 5, 11, 17, 35, 53})
    {
        auto frame = atv_test::semiempirical::make_h2();
        frame.span(kAtom_atomic_number)[0] = z;
        GFN2 method;
        method.set_solvation(water);
        EXPECT_THROW(method.calc_forces(frame), std::invalid_argument);
    }
}

TEST(GFN2, SetSolvationRejectsLattice)
{
    GFN2 method(0, 1, DftbBoundary::lattice);
    EXPECT_THROW(method.set_solvation(GBSA{"water"}), std::invalid_argument);
    EXPECT_FALSE(method.solvation());
}

TEST(GFN2, BuildRejectsSolventWithoutNeighborList)
{
    GFN2 method;
    method.set_solvation(GBSA{"water"});
    cpu::Context context;
    auto frame = atv_test::semiempirical::make_h2();
    EXPECT_THROW(method.build({context, frame}), std::invalid_argument);
}

TEST(Gfn2Gbsa, UpdateRejectsListThatOmitsAMolecularPair)
{
    auto frame = atv_test::semiempirical::make_h2();
    cpu::NeighborList<> list(.4, .01);
    cpu::FramePairs pairs(frame, list);
    cpu::semiempirical::internal::GfnBorn model("water", 2);
    const std::array numbers{1, 1};
    const std::array<std::array<double, 3>, 2> xyz{{{0., 0., 0.}, {.74 * units::kAngstromInBohr, 0., 0.}}};
    EXPECT_THROW(model.update(pairs.context(), numbers, xyz, false), std::runtime_error);
}
