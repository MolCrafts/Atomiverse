/// @file tests/cpu/semiempirical/test_gfn1_gbsa.cpp
/// @brief GFN1 GBSA energy components at fixed Mulliken charges.
#include "../../../src/cpu/semiempirical/gfn_born.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "cpu/semiempirical/gfn_gbsa_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

#include <algorithm>
#include <gtest/gtest.h>

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace
{
// xtb 6.8.0 --gfn 1 --gbsa <solvent> --grad --etemp 300 --acc 0.0001
// --chrg 0 (formamide) or 1 (hydronium), XYZ in Angstrom below.
// Freeze "charges" [e] to isolate Gelec, Gsasa and Gsolv [Eh] without SCC.
// The absolute 1e-4 eV limit covers the 2e-9 e residual and eight charge decimals.
template <std::size_t N>
auto check_components(const std::array<int, N>& z, std::array<std::array<double, 3>, N> xyz, std::string_view solvent,
                      std::array<double, N> mulliken, double polar, double surface, double total)
{
    cpu::Frame frame(N);
    for (std::size_t i = 0; i < N; ++i)
    {
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
        for (auto& coordinate : xyz[i])
            coordinate *= units::kAngstromInBohr;
        mulliken[i] = -mulliken[i]; // Shell SCC supplies electron excess.
    }
    cpu::NeighborList<> list(5., .01);
    cpu::FramePairs pairs(frame, list);
    using cpu::semiempirical::internal::GfnBorn;
    GfnBorn field(solvent, N, cpu::semiempirical::internal::GbsaFit::gfn1);
    field.update(pairs.context(), z, xyz, true);
    EXPECT_NEAR(field.energy(mulliken) * units::kHartreeInEv, total * units::kHartreeInEv, 1e-4);
    EXPECT_NEAR(field.electrostatic_energy() * units::kHartreeInEv, polar * units::kHartreeInEv, 1e-4);
    EXPECT_NEAR(field.surface_energy() * units::kHartreeInEv, surface * units::kHartreeInEv, 1e-4);
    std::array<std::array<double, 3>, N> gradient{};
    field.add_gradient(xyz, gradient);
    std::array<double, N> potential{};
    std::ranges::copy(field.potential(mulliken), potential.begin());
    return std::pair{gradient[1][0], potential};
}
} // namespace

TEST(Gfn1Gbsa, EnergySeparatesPolarAndSurfaceTermsOnFormamide)
{
    const auto water =
        check_components<6>({6, 8, 1, 7, 1, 1},
                            {{{0, 0, 0},
                              {1.22, .04, -.03},
                              {-.51, -.976, .08},
                              {-.736, 1.12, .02},
                              {-.205, 1.98, -.12},
                              {-1.732, 1.04, .06}}},
                            "water", {.47006609, -.62094756, .03036618, -.42533306, .27316378, .27268456},
                            -.017232049406, .004037213465, -.017761915562);
    // Same xtb 6.8.0 run at O x = 1.219 and 1.221 Angstrom.
    atv_test::semiempirical::check_response(water, {.47038734, -.62053812, .03016637, -.42570727, .27309118, .27260051},
                                            {.46974526, -.62135614, .03056548, -.42495945, .27323629, .27276855},
                                            -.017722077538, -.017801767987);
}

TEST(Gfn1Gbsa, EnergyUsesPhosphorusAndSulfurSolventColumns)
{
    check_components<5>({15, 16, 1, 1, 1},
                        {{{0, 0, 0}, {.12, -.08, 1.94}, {1.31, .03, -.53}, {-.62, 1.18, -.44}, {-.71, -1.11, -.48}}},
                        "water", {.09238773, -.31458504, .07003034, .07268309, .07948388}, -.004979626454,
                        -.001458967508, -.006719096556);
}

TEST(Gfn1Gbsa, EnergySeparatesPolarAndSurfaceTermsOnHydronium)
{
    constexpr std::array<std::array<double, 3>, 4> xyz{
        {{0, 0, .12}, {.98, .04, -.18}, {-.55, .822, -.16}, {-.50, -.806, -.22}}};
    const auto water = check_components<4>({8, 1, 1, 1}, xyz, "water", {-.53572274, .51602209, .51104992, .50865073},
                                           -.127368288832, .001646901692, -.140810918637);
    // Same xtb 6.8.0 run at H(1) x = 0.979 and 0.981 Angstrom.
    atv_test::semiempirical::check_response(water, {-.53569120, .51591762, .51108623, .50868736},
                                            {-.53575458, .51612702, .51101354, .50861402}, -.140824567015,
                                            -.140797283038);
    check_components<4>({8, 1, 1, 1}, xyz, "acetone", {-.52189924, .51131814, .50649643, .50408466}, -.124198452749,
                        -.000998977430, -.135230547917);
}

TEST(GFN1, SetSolvationUsesGfn1ProbeAndRejectsEditedCavity)
{
    GFN1 method;
    method.set_solvation(GBSA{"water"});
    const auto saved = method.solvation();
    if (!saved)
    {
        FAIL() << "Expected the selected GBSA fit";
    }
    auto water = std::get<GBSA>(*saved);
    // GFN1 water GBSA probe radius [Angstrom], xtb 6.8.0 param_gbsa_h2o.
    EXPECT_DOUBLE_EQ(water.probe_radius, .97604129);
    method.set_solvation(water);
    water.probe_radius += .1;
    EXPECT_THROW(method.set_solvation(water), std::invalid_argument);
    EXPECT_EQ(method.solvation(), saved);
}

TEST(GFN1, BuildRejectsGbsaWithoutNeighborList)
{
    GFN1 method;
    method.set_solvation(GBSA{"water"});
    cpu::Context context;
    auto frame = atv_test::semiempirical::make_h2();
    EXPECT_THROW(method.build({context, frame}), std::invalid_argument);
}
