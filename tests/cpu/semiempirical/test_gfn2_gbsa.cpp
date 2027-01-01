/// @file tests/cpu/semiempirical/test_gfn2_gbsa.cpp
/// @brief GFN2 solvent reaction energy and model validation.
#include "../../../src/cpu/semiempirical/gfn_born.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

#include <gtest/gtest.h>

using namespace ATV;
using namespace ATV::cpu::semiempirical;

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
    std::array<const basis_data::Gfn2ElementRow*, N> elements{};
    std::array<std::array<double, 3>, N> xyz{};
    for (std::size_t i = 0; i < N; ++i)
    {
        elements[i] = &basis_data::kGfn2Elements[i == 0 ? 3 : 0];
        frame.span(kAtom_x)[i] = positions[i][0];
        frame.span(kAtom_y)[i] = positions[i][1];
        frame.span(kAtom_z)[i] = positions[i][2];
        for (int d = 0; d < 3; ++d)
            xyz[i][d] = positions[i][d] * units::kAngstromInBohr;
    }
    cpu::NeighborList<> list(5., .01);
    cpu::FramePairs pairs(frame, list);
    cpu::semiempirical::internal::GfnBorn model(solvent, N);
    model.update(pairs.context(), elements, xyz, true);
    std::array<double, N> shift{};
    EXPECT_NEAR(model.add_potential(charges, shift) * units::kHartreeInEv, reference * units::kHartreeInEv, 1e-4);
    std::array<std::array<double, 3>, N> gradient{};
    model.add_gradient(xyz, gradient);
    return std::pair{gradient[1][0], shift};
}

// The same xtb 6.8.0 calculations at H(1) x = 0.959 and 0.961 Angstrom.
// Compare dGsolv/dx along the reference SCC solution. This includes both
// the explicit gradient and the potential times the response of the charges.
// A 0.002 Angstrom interval limits the effect of rounding charges to 1e-8 e
// to less than 0.001 eV/Angstrom at the molecular reaction potentials.
template <std::size_t N>
void check_response(const std::pair<double, std::array<double, N>>& derivatives, const std::array<double, N>& minus,
                    const std::array<double, N>& plus, double g_minus, double g_plus)
{
    constexpr double span = .002;
    const auto& [explicit_gradient, potential] = derivatives;
    double slope = explicit_gradient * units::kAngstromInBohr;
    for (std::size_t i = 0; i < N; ++i)
        slope += potential[i] * (plus[i] - minus[i]) / span;
    EXPECT_NEAR(slope * units::kHartreeInEv, (g_plus - g_minus) * units::kHartreeInEv / span, 1e-3);
}
} // namespace

TEST(Gfn2Gbsa, AddPotentialIncludesWaterSurfaceAndHydrogenBonding)
{
    const auto water = check_solvent<3>("water", {-.66805341, .33403995, .33401346}, -.011769578267);
    check_response(water, {-.66810528, .33404290, .33406238}, {-.66800163, .33403718, .33396445}, -.011765352072,
                   -.011773811475);
    check_solvent<3>("acetone", {-.66391692, .33195604, .33196088}, -.011434669684);
}

TEST(Gfn2Gbsa, AddPotentialIncludesChargedReactionFieldOnHydronium)
{
    check_solvent<4>("water", {-.40240293, .45910940, .46286947, .48042406}, -.141531601090);
    const auto acetone = check_solvent<4>("acetone", {-.43264272, .46909550, .47283522, .49071199}, -.147008312558);
    check_response(acetone, {-.43257523, .46892475, .47288836, .49076213},
                   {-.43271036, .46926662, .47278199, .49066175}, -.147010590335, -.147006047132);
}

TEST(Gfn2Gbsa, ConstructorRejectsUnfittedSolvent)
{
    EXPECT_THROW(static_cast<void>(GBSA{"ethanol"}), std::invalid_argument);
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
    const std::array elements{&basis_data::kGfn2Elements[0], &basis_data::kGfn2Elements[0]};
    const std::array<std::array<double, 3>, 2> xyz{{{0., 0., 0.}, {.74 * units::kAngstromInBohr, 0., 0.}}};
    EXPECT_THROW(model.update(pairs.context(), elements, xyz, false), std::runtime_error);
}
