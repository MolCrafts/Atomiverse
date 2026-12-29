#include <gtest/gtest.h>

#include "atomiverse/cpu/potentials/pair_coul_slater_cut.h"
#include "cpu/potentials/ghost_charge_helpers.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"

using namespace ATV;
using cpu::PairCoulSlaterCut;
namespace pot_test = atv_test::potentials;

TEST(PairCoulSlaterCut, DeclareGhostsReadsStableCharge)
{
    pot_test::expect_declares_ghost_charge_read_at_stable_freshness(PairCoulSlaterCut(1.2, 9));
}

TEST(PairCoulSlaterCut, LaunchHonorsForceAndStressRequests)
{
    pot_test::expect_force_and_stress_requests_independent(PairCoulSlaterCut(1.2, pot_test::kVirialCutoff));
}

TEST(PairCoulSlaterCut, SetSpecialBondsScalesScreenedPair)
{
    pot_test::expect_half_one_four_weight_halves_energy_and_force([] { return PairCoulSlaterCut(3, 9); });
}
