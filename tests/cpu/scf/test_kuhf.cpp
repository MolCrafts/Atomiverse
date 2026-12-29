/// @file tests/cpu/scf/test_kuhf.cpp
/// @brief Unit tests of `cpu::scf::KUHF` (cpu/scf/kuhf.h): what the constructor
///        stores, the plan the
///        constructor builds, and force validation. Driver shape
///        only, no SCF solve.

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

TEST(KUHF, ConstructorStoresOccupationChargeAndTolerance)
{
    cpu::scf::KUHF kuhf{cpu::scf::BasisSet::STO3G, 3, 1, 0, 1e-9, 40};
    EXPECT_EQ(kuhf.n_alpha(), 3);
    EXPECT_EQ(kuhf.n_beta(), 1);
    EXPECT_EQ(kuhf.charge(), 0);
    EXPECT_DOUBLE_EQ(kuhf.tol(), 1e-9);
}

TEST(KUHF, SetKPointsStoresTheMesh)
{
    cpu::scf::KUHF method{cpu::scf::BasisSet::STO3G, 1, 1};
    EXPECT_EQ(method.k_points().mesh, (std::array<int, 3>{1, 1, 1}));
    const ATV::electronic::MonkhorstPack mesh{{2, 1, 1}, /*gamma_centered=*/true, /*time_reversal=*/false};
    method.set_k_points(mesh);
    EXPECT_EQ(method.k_points(), mesh);
    method.set_k_points(cpu::scf::KUHF{cpu::scf::BasisSet::STO3G, 1, 1}.k_points());
    EXPECT_EQ(method.k_points().mesh, (std::array<int, 3>{1, 1, 1}));
}

TEST(KUHF, SetKPointsRefusesAFoldedOrEmptyMesh)
{
    cpu::scf::KUHF method{cpu::scf::BasisSet::STO3G, 1, 1};
    const auto before = method.k_points();
    try
    {
        method.set_k_points({.mesh = {3, 1, 1}});
        FAIL() << "accepted a folded mesh";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_NE(std::string(error.what()).find("time_reversal = false"), std::string::npos);
    }
    EXPECT_THROW(method.set_k_points({.mesh = {2, 0, 1}, .time_reversal = false}), std::invalid_argument);
    EXPECT_EQ(method.k_points(), before);
}

TEST(KUHF, DefaultBudgetIsIterationCap)
{
    cpu::scf::KUHF kuhf{cpu::scf::BasisSet::STO3G, 3, 1, 0, 1e-9, 40};
    EXPECT_EQ(kuhf.default_budget(), kuhf.max_iter());
}

TEST(KUHF, PlanHoldsOneStagePerScfPhaseAndEnergyCriterion)
{
    static_assert(std::is_base_of_v<cpu::Driver<ATV::scf::Phase>, cpu::scf::KUHF>,
                  "cpu::scf::KUHF must be cpu::Driver<scf::Phase>");
    static_assert(std::is_base_of_v<cpu::DriverNode, cpu::scf::KUHF>, "cpu::scf::KUHF must be a nestable DriverNode");
    static_assert(std::is_base_of_v<cpu::HF, cpu::scf::KUHF>, "cpu::scf::KUHF must carry the HF tag");
    static_assert(!std::is_base_of_v<cpu::Component, cpu::scf::KUHF>, "cpu::scf::KUHF must not be a Component");

    cpu::scf::KUHF kuhf{cpu::scf::BasisSet::STO3G, 3, 1, 0, 1e-9, 40};
    atv_test::scf::expect_plan_has_one_stage_per_phase(
        kuhf,
        std::array<ATV::scf::Phase, 5>{ATV::scf::Phase::fock, ATV::scf::Phase::mix, ATV::scf::Phase::diagonalize,
                                       ATV::scf::Phase::density, ATV::scf::Phase::check},
        std::array<const char*, 5>{"kuhf_fock", "kuhf_mix", "kuhf_diagonalize", "kuhf_density", "kuhf_check"},
        "kuhf_energy_delta");
}

TEST(KUHF, CalcForcesRejectsInvalidFillingWithoutWritingFrame)
{
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    frame.box = cpu::Box::cubic(2.);
    frame.meta.get(kEnergy) = 11;
    frame.span(kAtom_fx)[0] = 7;
    cpu::scf::KUHF method{cpu::scf::BasisSet::STO3G, 1, 1};
    EXPECT_THROW(method.calc_forces(frame), std::runtime_error);
    EXPECT_EQ(frame.meta.get(kEnergy), 11);
    EXPECT_EQ(frame.span(kAtom_fx)[0], 7);
}

TEST(KUHF, SetFftMeshRejectsEvenAndOverflowingAxes)
{
    cpu::scf::KUHF method{cpu::scf::BasisSet::STO3G, 1, 1};
    method.set_fft_mesh({3, 5, 7});
    EXPECT_THROW(method.set_fft_mesh({2, 3, 5}), std::invalid_argument);
    EXPECT_THROW(method.set_fft_mesh({65537, 1, 1}), std::invalid_argument);
    EXPECT_THROW(method.set_fft_mesh({4095, 4095, 4095}), std::invalid_argument);
    EXPECT_EQ(method.fft_mesh(), (std::array<int, 3>{3, 5, 7}));
}

TEST(KUHF, RunRejectsWrongMeshTotalWithoutWritingFrame)
{
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    frame.box = cpu::Box::cubic(2.0);
    frame.meta.get(kEnergy) = 11;
    frame.meta.get(kEnergyElectronic) = 12;
    cpu::scf::KUHF kuhf{cpu::scf::BasisSet::STO3G, 1, 0};
    kuhf.set_k_points({.mesh = {2, 1, 1}, .time_reversal = false});
    EXPECT_THROW(kuhf.calc_energy(frame), std::runtime_error);
    EXPECT_EQ(frame.meta.get(kEnergy), 11);
    EXPECT_EQ(frame.meta.get(kEnergyElectronic), 12);
    EXPECT_EQ(kuhf.iterations(), 0);
}

#endif // ATV_HAS_HF
