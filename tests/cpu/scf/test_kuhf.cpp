/// @file tests/cpu/scf/test_kuhf.cpp
/// @brief Unit tests of `cpu::scf::KUHF` (cpu/scf/kuhf.h): what the constructor
///        stores, the capability flags a parent driver reads, the plan the
///        constructor builds, and the refusal of `forces()`. Driver shape
///        only: the SCF solve stays in regressions/scf/periodic-hf.

#ifdef ATV_HAS_HF

#include <array>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/kuhf.h"

#include "cpu/scf/driver_plan_helpers.h"

using namespace ATV;

TEST(KUHF, ConstructorStoresKMeshOccupationChargeAndTolerance) {
    cpu::scf::KUHF kuhf{
        cpu::scf::BasisSet::STO3G, {2, 1, 1}, 3, 1, 0, 1e-9, 40};
    EXPECT_EQ(kuhf.k_mesh[0], 2);
    EXPECT_EQ(kuhf.k_mesh[1], 1);
    EXPECT_EQ(kuhf.k_mesh[2], 1);
    EXPECT_EQ(kuhf.n_alpha, 3);
    EXPECT_EQ(kuhf.n_beta, 1);
    EXPECT_EQ(kuhf.charge, 0);
    EXPECT_DOUBLE_EQ(kuhf.tol, 1e-9);
}

TEST(KUHF, ProvidesEnergyIsTrue) {
    cpu::scf::KUHF kuhf{
        cpu::scf::BasisSet::STO3G, {2, 1, 1}, 3, 1, 0, 1e-9, 40};
    EXPECT_TRUE(kuhf.provides_energy());
}

TEST(KUHF, ProvidesForceIsFalse) {
    cpu::scf::KUHF kuhf{
        cpu::scf::BasisSet::STO3G, {2, 1, 1}, 3, 1, 0, 1e-9, 40};
    EXPECT_FALSE(kuhf.provides_force());
}

TEST(KUHF, RequiresFullFrameIsTrue) {
    cpu::scf::KUHF kuhf{
        cpu::scf::BasisSet::STO3G, {2, 1, 1}, 3, 1, 0, 1e-9, 40};
    EXPECT_TRUE(kuhf.requires_full_frame());
}

TEST(KUHF, DefaultBudgetIsIterationCap) {
    cpu::scf::KUHF kuhf{
        cpu::scf::BasisSet::STO3G, {2, 1, 1}, 3, 1, 0, 1e-9, 40};
    EXPECT_EQ(kuhf.default_budget(), kuhf.max_iter);
}

TEST(KUHF, PlanHoldsOneStagePerScfPhaseAndEnergyCriterion) {
    static_assert(
        std::is_base_of_v<cpu::Driver<ATV::scf::Phase>, cpu::scf::KUHF>,
        "cpu::scf::KUHF must be cpu::Driver<scf::Phase>");
    static_assert(std::is_base_of_v<cpu::DriverNode, cpu::scf::KUHF>,
                  "cpu::scf::KUHF must be a nestable DriverNode");
    static_assert(std::is_base_of_v<cpu::HF, cpu::scf::KUHF>,
                  "cpu::scf::KUHF must carry the HF tag");
    static_assert(!std::is_base_of_v<cpu::Component, cpu::scf::KUHF>,
                  "cpu::scf::KUHF must not be a Component");

    cpu::scf::KUHF kuhf{
        cpu::scf::BasisSet::STO3G, {2, 1, 1}, 3, 1, 0, 1e-9, 40};
    atv_test::scf::expect_plan_has_one_stage_per_phase(
        kuhf,
        std::array<ATV::scf::Phase, 5>{
            ATV::scf::Phase::fock, ATV::scf::Phase::mix,
            ATV::scf::Phase::diagonalize, ATV::scf::Phase::density,
            ATV::scf::Phase::check},
        std::array<const char*, 5>{"kuhf_fock", "kuhf_mix", "kuhf_diagonalize",
                                   "kuhf_density", "kuhf_check"},
        "kuhf_energy_delta");
}

TEST(KUHF, ForcesThrowsNamingTheMissingKernel) {
    cpu::scf::KUHF kuhf{
        cpu::scf::BasisSet::STO3G, {2, 1, 1}, 3, 1, 0, 1e-9, 40};
    cpu::Frame frame;
    try {
        kuhf.forces(frame);
        FAIL() << "forces must throw";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("kuhf_nuclear_forces"),
                  std::string::npos);
    }
}

TEST(KUHF, RunRejectsWrongMeshTotalWithoutWritingFrame) {
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] =
        0;
    frame.box = cpu::Box::cubic(2.0);
    frame.meta.get(kEnergy) = 11;
    frame.meta.get(kEnergyElectronic) = 12;
    cpu::scf::KUHF kuhf{cpu::scf::BasisSet::STO3G, {2, 1, 1}, 1, 0};
    EXPECT_THROW(kuhf.run(frame), std::runtime_error);
    EXPECT_EQ(frame.meta.get(kEnergy), 11);
    EXPECT_EQ(frame.meta.get(kEnergyElectronic), 12);
    EXPECT_EQ(kuhf.iterations(), 0);
}

#endif // ATV_HAS_HF
