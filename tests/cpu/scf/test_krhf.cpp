/// @file tests/cpu/scf/test_krhf.cpp
/// @brief Unit tests of `cpu::scf::KRHF` (cpu/scf/krhf.h): what the constructor
///        stores, the plan the
///        constructor builds, and force validation. Driver shape
///        only, no SCF solve.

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

TEST(KRHF, ConstructorStoresChargeAndTolerance)
{
    cpu::scf::KRHF krhf{cpu::scf::BasisSet::STO3G, 0, 1e-9, 40};
    EXPECT_EQ(krhf.charge(), 0);
    EXPECT_DOUBLE_EQ(krhf.tol(), 1e-9);
    EXPECT_EQ(krhf.sigma_ha(), 0);
}

TEST(KRHF, SetKPointsStoresTheMesh)
{
    cpu::scf::KRHF method{cpu::scf::BasisSet::STO3G};
    EXPECT_EQ(method.k_points().mesh, (std::array<int, 3>{1, 1, 1}));
    const ATV::electronic::MonkhorstPack mesh{{2, 1, 1}, /*gamma_centered=*/true, /*time_reversal=*/false};
    method.set_k_points(mesh);
    EXPECT_EQ(method.k_points(), mesh);
    method.set_k_points(cpu::scf::KRHF{cpu::scf::BasisSet::STO3G}.k_points());
    EXPECT_EQ(method.k_points().mesh, (std::array<int, 3>{1, 1, 1}));
}

TEST(KRHF, SetKPointsRefusesAFoldedOrEmptyMesh)
{
    cpu::scf::KRHF method{cpu::scf::BasisSet::STO3G};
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

TEST(KRHF, ConstructorRejectsInvalidWidth)
{
    for (double width : {-0.1, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(cpu::scf::KRHF(cpu::scf::BasisSet::STO3G, 0, 1e-9, 40, width), std::invalid_argument);
}

TEST(KRHF, DefaultBudgetIsIterationCap)
{
    cpu::scf::KRHF krhf{cpu::scf::BasisSet::STO3G, 0, 1e-9, 40};
    EXPECT_EQ(krhf.default_budget(), krhf.max_iter());
}

TEST(KRHF, PlanHoldsOneStagePerScfPhaseAndEnergyCriterion)
{
    static_assert(std::is_base_of_v<cpu::Driver<ATV::scf::Phase>, cpu::scf::KRHF>,
                  "cpu::scf::KRHF must be cpu::Driver<scf::Phase>");
    static_assert(std::is_base_of_v<cpu::DriverNode, cpu::scf::KRHF>, "cpu::scf::KRHF must be a nestable DriverNode");
    static_assert(std::is_base_of_v<cpu::HF, cpu::scf::KRHF>, "cpu::scf::KRHF must carry the HF tag");
    static_assert(!std::is_base_of_v<cpu::Component, cpu::scf::KRHF>, "cpu::scf::KRHF must not be a Component");

    cpu::scf::KRHF krhf{cpu::scf::BasisSet::STO3G, 0, 1e-9, 40};
    atv_test::scf::expect_plan_has_one_stage_per_phase(
        krhf,
        std::array<ATV::scf::Phase, 5>{ATV::scf::Phase::fock, ATV::scf::Phase::mix, ATV::scf::Phase::diagonalize,
                                       ATV::scf::Phase::density, ATV::scf::Phase::check},
        std::array<const char*, 5>{"krhf_fock", "krhf_mix", "krhf_diagonalize", "krhf_density", "krhf_check"},
        "krhf_energy_delta");
}

TEST(KRHF, CalcForcesRejectsInvalidFillingWithoutWritingFrame)
{
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    frame.box = cpu::Box::cubic(2.);
    frame.meta.get(kEnergy) = 11;
    frame.span(kAtom_fx)[0] = 7;
    cpu::scf::KRHF method{cpu::scf::BasisSet::STO3G, 0, 1e-9, 40, 0.1};
    EXPECT_THROW(method.calc_forces(frame), std::invalid_argument);
    EXPECT_EQ(frame.meta.get(kEnergy), 11);
    EXPECT_EQ(frame.span(kAtom_fx)[0], 7);
}

TEST(KRHF, SetFftMeshRejectsEvenAndOverflowingAxes)
{
    cpu::scf::KRHF method{cpu::scf::BasisSet::STO3G, 0, 1e-9, 40, 0.1};
    method.set_fft_mesh({3, 5, 7});
    EXPECT_THROW(method.set_fft_mesh({2, 3, 5}), std::invalid_argument);
    EXPECT_THROW(method.set_fft_mesh({65537, 1, 1}), std::invalid_argument);
    EXPECT_THROW(method.set_fft_mesh({4095, 4095, 4095}), std::invalid_argument);
    EXPECT_EQ(method.fft_mesh(), (std::array<int, 3>{3, 5, 7}));
}

#endif // ATV_HAS_HF
