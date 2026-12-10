/// @file tests/cpu/scf/test_dhf.cpp
/// @brief Unit tests of `cpu::scf::DHF` (cpu/scf/dhf.h): what the
///        constructor stores, the capability flags a parent driver reads,
///        the plan the constructor builds, and the refusal of `forces()`.
///        No SCF solve: that stays in regressions/scf/ghf.

#include <array>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/dhf.h"

#include "cpu/scf/driver_plan_helpers.h"

using namespace ATV;

TEST(DHF, ConstructorStoresChargeToleranceAndIterationCap) {
    cpu::scf::DHF dhf{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80};
    EXPECT_EQ(dhf.charge, 0);
    EXPECT_DOUBLE_EQ(dhf.tol, 1e-10);
    EXPECT_EQ(dhf.max_iter, 80);
}

TEST(DHF, ProvidesEnergyIsTrue) {
    cpu::scf::DHF dhf{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80};
    EXPECT_TRUE(dhf.provides_energy());
}

TEST(DHF, ProvidesForceIsFalse) {
    cpu::scf::DHF dhf{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80};
    EXPECT_FALSE(dhf.provides_force());
}

TEST(DHF, RequiresFullFrameIsTrue) {
    cpu::scf::DHF dhf{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80};
    EXPECT_TRUE(dhf.requires_full_frame());
}

TEST(DHF, DefaultBudgetIsIterationCap) {
    cpu::scf::DHF dhf{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80};
    EXPECT_EQ(dhf.default_budget(), dhf.max_iter);
}

TEST(DHF, PlanHoldsOneStagePerScfPhaseAndEnergyCriterion) {
    static_assert(
        std::is_base_of_v<cpu::Driver<ATV::scf::Phase>, cpu::scf::DHF>,
        "cpu::scf::DHF must be cpu::Driver<scf::Phase>");
    static_assert(std::is_base_of_v<cpu::DriverNode, cpu::scf::DHF>,
                  "cpu::scf::DHF must be a nestable DriverNode");
    static_assert(std::is_base_of_v<cpu::HF, cpu::scf::DHF>,
                  "cpu::scf::DHF must carry the HF tag");
    static_assert(!std::is_base_of_v<cpu::Component, cpu::scf::DHF>,
                  "cpu::scf::DHF must not be a Component");

    cpu::scf::DHF dhf{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80};
    atv_test::scf::expect_plan_has_one_stage_per_phase(
        dhf,
        std::array<ATV::scf::Phase, 5>{
            ATV::scf::Phase::fock, ATV::scf::Phase::mix,
            ATV::scf::Phase::diagonalize, ATV::scf::Phase::density,
            ATV::scf::Phase::check},
        std::array<const char*, 5>{"dhf_fock", "dhf_mix", "dhf_diagonalize",
                                   "dhf_density", "dhf_check"},
        "dhf_energy_delta");
}

TEST(DHF, ForcesThrowsNamingTheMissingKernel) {
    cpu::scf::DHF dhf{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80};
    cpu::Frame frame;
    try {
        dhf.forces(frame);
        FAIL() << "forces must throw";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("dhf_nuclear_forces"),
                  std::string::npos);
    }
}
