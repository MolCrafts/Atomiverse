/// @file tests/cpu/scf/test_krhf.cpp
/// @brief Unit tests of `cpu::scf::KRHF` (cpu/scf/krhf.h): what the constructor
///        stores, the capability flags a parent driver reads, the plan the
///        constructor builds, and the refusal of `forces()`. Driver shape
///        only: the SCF solve stays in regressions/scf/periodic-hf.

#ifdef ATV_HAS_HF

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/krhf.h"

#include "cpu/scf/driver_plan_helpers.h"

using namespace ATV;

TEST(KRHF, ConstructorStoresKMeshChargeAndTolerance) {
    cpu::scf::KRHF krhf{cpu::scf::BasisSet::STO3G, {2, 1, 1}, 0, 1e-9, 40};
    EXPECT_EQ(krhf.k_mesh[0], 2);
    EXPECT_EQ(krhf.k_mesh[1], 1);
    EXPECT_EQ(krhf.k_mesh[2], 1);
    EXPECT_EQ(krhf.charge, 0);
    EXPECT_DOUBLE_EQ(krhf.tol, 1e-9);
    EXPECT_EQ(krhf.sigma_ha, 0);
}

TEST(KRHF, ConstructorRejectsInvalidWidth) {
    for (double width : {-0.1, std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(cpu::scf::KRHF(cpu::scf::BasisSet::STO3G, {1, 1, 1}, 0,
                                    1e-9, 40, width),
                     std::invalid_argument);
}

TEST(KRHF, ProvidesEnergyIsTrue) {
    cpu::scf::KRHF krhf{cpu::scf::BasisSet::STO3G, {2, 1, 1}, 0, 1e-9, 40};
    EXPECT_TRUE(krhf.provides_energy());
}

TEST(KRHF, ProvidesForceIsFalse) {
    cpu::scf::KRHF krhf{cpu::scf::BasisSet::STO3G, {2, 1, 1}, 0, 1e-9, 40};
    EXPECT_FALSE(krhf.provides_force());
}

TEST(KRHF, RequiresFullFrameIsTrue) {
    cpu::scf::KRHF krhf{cpu::scf::BasisSet::STO3G, {2, 1, 1}, 0, 1e-9, 40};
    EXPECT_TRUE(krhf.requires_full_frame());
}

TEST(KRHF, DefaultBudgetIsIterationCap) {
    cpu::scf::KRHF krhf{cpu::scf::BasisSet::STO3G, {2, 1, 1}, 0, 1e-9, 40};
    EXPECT_EQ(krhf.default_budget(), krhf.max_iter);
}

TEST(KRHF, PlanHoldsOneStagePerScfPhaseAndEnergyCriterion) {
    static_assert(
        std::is_base_of_v<cpu::Driver<ATV::scf::Phase>, cpu::scf::KRHF>,
        "cpu::scf::KRHF must be cpu::Driver<scf::Phase>");
    static_assert(std::is_base_of_v<cpu::DriverNode, cpu::scf::KRHF>,
                  "cpu::scf::KRHF must be a nestable DriverNode");
    static_assert(std::is_base_of_v<cpu::HF, cpu::scf::KRHF>,
                  "cpu::scf::KRHF must carry the HF tag");
    static_assert(!std::is_base_of_v<cpu::Component, cpu::scf::KRHF>,
                  "cpu::scf::KRHF must not be a Component");

    cpu::scf::KRHF krhf{cpu::scf::BasisSet::STO3G, {2, 1, 1}, 0, 1e-9, 40};
    atv_test::scf::expect_plan_has_one_stage_per_phase(
        krhf,
        std::array<ATV::scf::Phase, 5>{
            ATV::scf::Phase::fock, ATV::scf::Phase::mix,
            ATV::scf::Phase::diagonalize, ATV::scf::Phase::density,
            ATV::scf::Phase::check},
        std::array<const char*, 5>{"krhf_fock", "krhf_mix", "krhf_diagonalize",
                                   "krhf_density", "krhf_check"},
        "krhf_energy_delta");
}

TEST(KRHF, ForcesThrowsNamingTheMissingKernel) {
    cpu::scf::KRHF krhf{cpu::scf::BasisSet::STO3G, {2, 1, 1}, 0, 1e-9, 40};
    cpu::Frame frame;
    try {
        krhf.forces(frame);
        FAIL() << "forces must throw";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("krhf_nuclear_forces"),
                  std::string::npos);
    }
}

#endif // ATV_HAS_HF
