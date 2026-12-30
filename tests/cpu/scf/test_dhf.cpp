/// @file tests/cpu/scf/test_dhf.cpp
/// @brief Unit tests of `cpu::scf::DHF` (cpu/scf/dhf.h): what the
///        constructor stores, the plan the constructor builds, and the contract of `calc_forces()`,
///        and a hydrogen molecule cut by the cell faces.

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

#include "cpu/scf/dhf_helpers.h"
#include "cpu/scf/driver_plan_helpers.h"
#include "support/wrapped_molecule.h"

using namespace ATV;

TEST(DHF, ConstructorStoresChargeToleranceAndIterationCap)
{
    cpu::scf::DHF dhf{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80};
    EXPECT_EQ(dhf.charge(), 0);
    EXPECT_DOUBLE_EQ(dhf.tol(), 1e-10);
    EXPECT_EQ(dhf.max_iter(), 80);
}

TEST(DHF, DefaultBudgetIsIterationCap)
{
    cpu::scf::DHF dhf{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80};
    EXPECT_EQ(dhf.default_budget(), dhf.max_iter());
}

TEST(DHF, PlanHoldsOneStagePerScfPhaseAndEnergyCriterion)
{
    static_assert(std::is_base_of_v<cpu::Driver<ATV::scf::Phase>, cpu::scf::DHF>,
                  "cpu::scf::DHF must be cpu::Driver<scf::Phase>");
    static_assert(std::is_base_of_v<cpu::DriverNode, cpu::scf::DHF>, "cpu::scf::DHF must be a nestable DriverNode");
    static_assert(std::is_base_of_v<cpu::HF, cpu::scf::DHF>, "cpu::scf::DHF must carry the HF tag");
    static_assert(!std::is_base_of_v<cpu::Component, cpu::scf::DHF>, "cpu::scf::DHF must not be a Component");

    cpu::scf::DHF dhf{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80};
    atv_test::scf::expect_plan_has_one_stage_per_phase(
        dhf,
        std::array<ATV::scf::Phase, 5>{ATV::scf::Phase::fock, ATV::scf::Phase::mix, ATV::scf::Phase::diagonalize,
                                       ATV::scf::Phase::density, ATV::scf::Phase::check},
        std::array<const char*, 5>{"dhf_fock", "dhf_mix", "dhf_diagonalize", "dhf_density", "dhf_check"},
        "dhf_energy_delta");
}

TEST(DHF, ProvidesForceOnlyForPointNuclei)
{
    cpu::scf::DHF point{cpu::scf::BasisSet::STO3G};
    cpu::scf::DHF finite{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80, {{1, 2e9}}};
    cpu::scf::DHF truncated{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80, {}, {}, false};
    EXPECT_TRUE(point.with_ssss());
    EXPECT_FALSE(finite.with_ssss());
    EXPECT_TRUE(point.provides_force());
    EXPECT_FALSE(finite.provides_force());
    EXPECT_FALSE(truncated.provides_force());
    cpu::Frame frame;
    EXPECT_THROW(truncated.calc_forces(frame), std::runtime_error);
    EXPECT_THROW(finite.calc_forces(frame), std::runtime_error);
    point.set_gaunt(true);
    EXPECT_FALSE(point.with_ssss());
    EXPECT_FALSE(point.provides_force());
    EXPECT_THROW(point.calc_forces(frame), std::runtime_error);
    point.set_gaunt(false);
    EXPECT_TRUE(point.provides_force());
}

TEST(DHF, CalcEnergyOfAWrappedMoleculeEqualsTheWholeOne)
{
    cpu::Frame h2(2);
    for (int i = 0; i < 2; ++i)
    {
        h2.span(kAtom_atomic_number)[i] = 1;
        h2.span(kAtom_x)[i] = h2.span(kAtom_y)[i] = h2.span(kAtom_z)[i] = 0.43 * i;
    }
    h2.box = cpu::Box::cubic(12.0);
    cpu::scf::DHF dhf{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80};
    atv_test::expect_wrap_changes_nothing(h2, [&](cpu::Frame& f) { dhf.calc_energy(f); }, 1e-7);
}

TEST(DHF, NuclearAttractionMatchesNormalizedSpinorBlocks)
{
    // PySCF 2.15.1 HCl/6-31G at hcl(), set_nuc_mod per species below.
    // int1e_nuc_spinor, int1e_spnucsp_spinor and the latter divided by 4c².
    atv_test::Reference in("dhf_attraction");
    using Map = std::map<int, double>;
    for (const auto& exponents : {Map{}, Map{{17, 4e8}, {1, 2e9}}, Map{{17, 4e8}}, Map{{17, 1e22}, {1, 1e22}}})
    {
        const cpu::scf::DHF method{cpu::scf::BasisSet::Pople631G, 0, 1e-11, 200, exponents, 1e-8};
        const auto [v, w] = method.nuclear_attraction(atv_test::scf::hcl());
        constexpr double c = 137.03599967994;
        const cpu::linalg::CplxMatrix small = w / (4 * c * c);
        for (const auto* block : {&v, &w, &small})
        {
            ASSERT_EQ(block->shape(0), 30U);
            ASSERT_EQ(block->shape(1), 30U);
            const auto reference = atv_test::scf::spinor_matrix(in, 30);
            EXPECT_LE(xt::amax(xt::abs(*block - reference))(), 1e-8);
        }
    }
}
