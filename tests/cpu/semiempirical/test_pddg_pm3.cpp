/// @file tests/cpu/semiempirical/test_pddg_pm3.cpp
/// @brief PDDG/PM3 molecular Frame results and model selection.
#include "atomiverse/cpu/semiempirical/pddg_pm3.h"
#include "atomiverse/cpu/semiempirical/pm3.h"
#include "atomiverse/semiempirical/nddo_parameters.h"
#include "qm_molecule_helpers.h"

#include <array>
#include <vector>

namespace
{
using namespace ATV;
using cpu::semiempirical::PDDGPM3;
using semiempirical::SemiEmpiricalMethod;

struct Site
{
    int z;
    std::array<double, 3> position;
    double charge;
    std::array<double, 3> gradient;
};

// AmberTools 26.0 sqm -O -i sqm.in -o sqm.out, qm_theory='PDDG-PM3',
// qmcharge=0, maxcyc=0, verbosity=4, tight_p_conv=1, scfconv=1.d-10,
// itrmax=1000. Input positions [Å], Mulliken Charge [e] rounded to 0.001 e,
// Forces on QM atoms [kcal/mol/Å], Total SCF energy and Heat of formation [eV].
// The printed vectors are gradients. Negate them to get F = -dE/dR.
void check_sqm(const std::vector<Site>& sites, double energy_ev, double heat_ev)
{
    cpu::Frame frame(static_cast<LocalInt>(sites.size()));
    for (std::size_t i = 0; i < sites.size(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = sites[i].z;
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(sites[i].position[0]);
        frame.span(kAtom_y)[i] = static_cast<StorageReal>(sites[i].position[1]);
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(sites[i].position[2]);
    }
    PDDGPM3 method;
    constexpr double kcal_per_ev = 23.061;
    method.set_convergence(1.e-10, 1.e-10 / kcal_per_ev);
    const auto& result = method.calc_forces(frame);
    ASSERT_EQ(result.method, SemiEmpiricalMethod::PDDGPM3);
    EXPECT_NEAR(result.total_energy_ev, energy_ev, 1.e-3);
    EXPECT_NEAR(method.last_heat_of_formation(), heat_ev, 1.e-3);
    ASSERT_EQ(result.mulliken_charges.size(), sites.size());
    ASSERT_EQ(result.forces_ev_a.size(), 3 * sites.size());
    for (std::size_t i = 0; i < sites.size(); ++i)
    {
        SCOPED_TRACE(i);
        EXPECT_NEAR(result.mulliken_charges[i], sites[i].charge, 6.e-4);
        for (int d = 0; d < 3; ++d)
            EXPECT_NEAR(result.forces_ev_a[3 * i + d], -sites[i].gradient[d] / kcal_per_ev, 2.e-3) << d;
    }
}
} // namespace

TEST(PDDGPM3, CalcForcesMatchesSqmDistortedWater)
{
    check_sqm({{8, {0, 0, 0}, -.388, {-3.96443648089751, -12.92843996131590, -1.39015483455009}},
               {1, {.96, 0, 0}, .194, {5.65318967523636, 1.27690426874041, .13730153427318}},
               {1, {-.24, .93, .10}, .194, {-1.68875319433885, 11.65153569257549, 1.25285330027691}}},
              -327.81736788, -2.28617328);
}

TEST(PDDGPM3, CalcForcesMatchesSqmAmmonia)
{
    check_sqm({{7, {.02, .03, .13}, -.110, {-5.81165313971045, 25.11149161224203, 8.52763904911631}},
               {1, {.94, .08, -.26}, .037, {9.92671151194268, 2.02957697520409, -4.10772499803464}},
               {1, {-.48, .81, -.18}, .036, {6.58328901592174, -8.60475314482737, 3.27405761301648}},
               {1, {-.43, -.80, -.24}, .037, {-10.69834738815397, -18.53631544261876, -7.69397166409815}}},
              -209.92264206, -.46675417);
}

TEST(PDDGPM3, CalcForcesMatchesSqmFormamide)
{
    check_sqm({{6, {0, 0, 0}, .152, {1.96038950079729, 51.72245498257227, -13.41385980188566}},
               {8, {1.20, .03, .11}, -.395, {-55.98987739017424, -6.97513117023843, 2.89400146677127}},
               {7, {-.71, 1.13, -.02}, -.084, {35.10116836825937, -65.36392151663382, 5.97597860677007}},
               {1, {-.52, -.94, .04}, .119, {15.69428562690339, 21.92747715031024, 4.20368903994269}},
               {1, {-.25, 2.02, -.09}, .111, {16.62869319324615, 9.58146867326152, -3.44759647522950}},
               {1, {-1.70, 1.05, .06}, .096, {-13.39465929903195, -10.89234811927179, 3.78778716363112}}},
              -626.74421031, -1.67829618);
}

TEST(PDDGPM3, CalcEnergyDiffersFromPm3AndRejectsMissingRowOnReuse)
{
    auto frame = atv_test::semiempirical::make_h2();
    PDDGPM3 method;
    const double pm3 = cpu::semiempirical::PM3{}.calc_energy(frame).total_energy_ev;
    EXPECT_NE(method.calc_energy(frame).total_energy_ev, pm3);
    frame.span(kAtom_atomic_number)[0] = 9;
    EXPECT_EQ(semiempirical::nddo_parameter(SemiEmpiricalMethod::PDDGPM3, 9), nullptr);
    atv_test::semiempirical::expect_throw_has<std::runtime_error>([&] { method.calc_energy(frame); },
                                                                  {"parameters", "atomic number 9"});
    EXPECT_FALSE(method.last_result().converged);
}
