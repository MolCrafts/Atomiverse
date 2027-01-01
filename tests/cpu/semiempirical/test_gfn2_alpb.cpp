/// @file tests/cpu/semiempirical/test_gfn2_alpb.cpp
/// @brief GFN2 ALPB solvation energies and forces.

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string_view>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

// xtb 6.8.0 (103e542) --gfn 2 --alpb <solvent> --grad --acc 0.01 --etemp 0
// --chrg <charge>. Singlets in the 1 M gas/solution reference state.
// Input in Angstrom. Total energy and Gsolv in Eh, charges in e, gradient in Eh/Bohr.
// The absolute limits cover 2e-7 e SCC convergence, 8 charge decimals and
// propagation of the density error through the analytic force.
namespace
{
template <std::size_t N>
void check_alpb(const std::array<int, N>& numbers, const std::array<std::array<double, 3>, N>& xyz, int charge,
                std::string_view solvent, double total, double gsolv, const std::array<double, N>& charges,
                const std::array<std::array<double, 3>, N>& gradient)
{
    SCOPED_TRACE(solvent);
    cpu::Frame frame(N);
    frame.box = cpu::Box::cubic(20.);
    for (std::size_t i = 0; i < N; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = numbers[i];
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    GFN2 method{charge};
    method.set_convergence(2e-7);
    method.set_solvation(ALPB{solvent});
    method.calc_forces(frame);
    EXPECT_NEAR(method.last_energy(), total * units::kHartreeInEv, 1e-4);
    EXPECT_NEAR(method.last_solvation_energy(), gsolv * units::kHartreeInEv, 1e-4);
    ASSERT_EQ(method.last_charges().size(), N);
    for (std::size_t i = 0; i < N; ++i)
    {
        EXPECT_NEAR(method.last_charges()[i], charges[i], 1e-4);
        std::size_t axis = 0;
        for (const auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            EXPECT_NEAR(frame.span(key)[i], -gradient[i][axis] * units::kHartreePerBohrInEvPerAngstrom, 1e-3);
            ++axis;
        }
    }
}
} // namespace

TEST(GFN2, CalcForcesIncludesAlpbOnFormamide)
{
    constexpr std::array<int, 6> z{6, 8, 1, 7, 1, 1};
    constexpr std::array<std::array<double, 3>, 6> xyz{{{0, 0, 0},
                                                        {1.22, .04, -.03},
                                                        {-.51, -.976, .08},
                                                        {-.736, 1.12, .02},
                                                        {-.205, 1.98, -.12},
                                                        {-1.732, 1.04, .06}}};
    check_alpb<6>(z, xyz, 0, "water", -10.655454024463, -0.019795531769,
                  {0.26101652, -0.51964880, 0.02023535, -0.28918540, 0.26499177, 0.26259055},
                  {{{-3.4389633269309E-03, -1.2295315759671E-02, -6.4678474860981E-03},
                    {-5.9156303283292E-03, 5.2821951175357E-03, 3.3510099119789E-03},
                    {4.5797414361495E-03, -6.2385899458206E-03, 1.1091816876919E-03},
                    {-1.0034575950977E-02, 1.4456218831871E-02, 3.9680174520245E-03},
                    {1.0323566158748E-02, 5.4023863057263E-03, -3.0656690222210E-03},
                    {4.4858620113397E-03, -6.6068945496422E-03, 1.1053074566237E-03}}});
    check_alpb<6>(z, xyz, 0, "acetone", -10.653865559393, -0.014533344135,
                  {0.25411708, -0.46925641, 0.01438523, -0.27648433, 0.24406787, 0.23317056},
                  {{{-1.8738552621764E-02, -7.0675021237703E-03, -6.0386397210164E-03},
                    {3.7106277512659E-03, 4.7632577415032E-03, 3.1838845964976E-03},
                    {6.2515353472381E-03, -5.7288100239455E-03, 1.0380581988105E-03},
                    {-6.5284569636170E-03, 1.0230613789113E-02, 3.6339349708239E-03},
                    {1.1116200909538E-02, 5.4990162430787E-03, -3.0427718794090E-03},
                    {4.1886455773387E-03, -7.6965756259789E-03, 1.2255338342934E-03}}});
}

TEST(GFN2, CalcForcesIncludesAlpbOnHydronium)
{
    constexpr std::array<int, 4> z{8, 1, 1, 1};
    constexpr std::array<std::array<double, 3>, 4> xyz{
        {{0, 0, .12}, {.98, .04, -.18}, {-.55, .822, -.16}, {-.50, -.806, -.22}}};
    check_alpb<4>(z, xyz, 1, "water", -5.246421404138, -0.165729770705,
                  {-0.47642658, 0.49764308, 0.49213766, 0.48664584},
                  {{{4.1063814533140E-03, -9.4643994521008E-03, 2.0630929686166E-02},
                    {3.0304224617955E-02, 1.1802420371438E-03, -6.3382590950532E-03},
                    {-2.0308107769548E-02, 2.1710185822682E-02, -8.0469450795661E-03},
                    {-1.4102498301721E-02, -1.3426028407725E-02, -6.2457255115468E-03}}});
    check_alpb<4>(z, xyz, 1, "acetone", -5.215006065898, -0.131890977100,
                  {-0.42148306, 0.47940632, 0.47330553, 0.46877122},
                  {{{4.2940208979781E-03, -9.5651347808555E-03, 2.0484593033102E-02},
                    {2.8457578418049E-02, 1.1140446507221E-03, -6.2473885783497E-03},
                    {-1.9453871266402E-02, 1.9852226412668E-02, -8.1227658761873E-03},
                    {-1.3297728049626E-02, -1.1401136282535E-02, -6.1144385785650E-03}}});
}

TEST(GFN2, BuildRejectsAlpbWithoutFullList)
{
    cpu::Context context;
    auto frame = qm::make_h2();
    GFN2 method;
    method.set_solvation(ALPB{"water"});
    EXPECT_THROW(method.build({context, frame}), std::invalid_argument);
}

TEST(GFN2, SetSolvationRestoresVacuumAfterSolventChange)
{
    GFN2 method;
    auto frame = qm::make_stretched_water();
    method.calc_forces(frame);
    const auto vacuum = frame;
    for (const auto* solvent : {"water", "acetone"})
    {
        method.set_solvation(ALPB{solvent});
        EXPECT_TRUE(method.last_charges().empty());
        EXPECT_EQ(method.last_scc_iterations(), 0);
        EXPECT_TRUE(std::isnan(method.last_solvation_energy()));
        method.calc_forces(frame);
        EXPECT_NE(method.last_charges()[0], vacuum.span(kAtom_charge)[0]);
    }
    method.set_solvation(std::nullopt);
    method.calc_forces(frame);
    EXPECT_EQ(method.last_solvation_energy(), 0.);
    EXPECT_EQ(frame.meta.get(kEnergy), vacuum.meta.get(kEnergy));
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        EXPECT_EQ(frame.span(kAtom_charge)[i], vacuum.span(kAtom_charge)[i]);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            EXPECT_EQ(frame.span(key)[i], vacuum.span(key)[i]);
    }
}
