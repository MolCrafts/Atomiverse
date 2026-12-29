/// @file tests/cpu/scf/test_complex_ghf.cpp
/// @brief Unit tests of `cpu::scf::ComplexGHF` (cpu/scf/complex_ghf.h): what
///        the constructor stores, the plan the constructor builds, and the refusal of
///        `calc_forces()`, and a hydrogen molecule cut by the cell faces.
///
/// The spinor integral kernels (`sigma_dot`, `int1e_spnucsp`,
/// `x2c1e_get_hcore`) are tested in internal/test_complex_ghf.cpp.

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/complex_ghf.h"

#include "cpu/scf/driver_plan_helpers.h"
#include "support/wrapped_molecule.h"

using namespace ATV;

namespace
{

cpu::Frame h2()
{
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_x)[1] = 0.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = 0.74;
    f.box = cpu::Box::cubic(30.0);
    return f;
}

} // namespace

TEST(ComplexGHF, ConstructorStoresChargeToleranceAndX2cFlag)
{
    cpu::scf::ComplexGHF ghf{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80, true};
    EXPECT_EQ(ghf.charge(), 0);
    EXPECT_DOUBLE_EQ(ghf.tol(), 1e-10);
    EXPECT_DOUBLE_EQ(ghf.residual_tol(), 1e-5);
    EXPECT_TRUE(ghf.x2c());
}

TEST(ComplexGHF, DefaultBudgetIsIterationCap)
{
    cpu::scf::ComplexGHF ghf{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80, true};
    EXPECT_EQ(ghf.default_budget(), ghf.max_iter());
}

TEST(ComplexGHF, PlanHoldsOneStagePerScfPhaseAndEnergyCriterion)
{
    static_assert(std::is_base_of_v<cpu::Driver<ATV::scf::Phase>, cpu::scf::ComplexGHF>,
                  "cpu::scf::ComplexGHF must be cpu::Driver<scf::Phase>");
    static_assert(std::is_base_of_v<cpu::DriverNode, cpu::scf::ComplexGHF>,
                  "cpu::scf::ComplexGHF must be a nestable DriverNode");
    static_assert(std::is_base_of_v<cpu::HF, cpu::scf::ComplexGHF>, "cpu::scf::ComplexGHF must carry the HF tag");
    static_assert(!std::is_base_of_v<cpu::Component, cpu::scf::ComplexGHF>,
                  "cpu::scf::ComplexGHF must not be a Component");

    cpu::scf::ComplexGHF ghf{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80, true};
    atv_test::scf::expect_plan_has_one_stage_per_phase(
        ghf,
        std::array<ATV::scf::Phase, 5>{ATV::scf::Phase::fock, ATV::scf::Phase::mix, ATV::scf::Phase::diagonalize,
                                       ATV::scf::Phase::density, ATV::scf::Phase::check},
        std::array<const char*, 5>{"complex_ghf_fock", "complex_ghf_mix", "complex_ghf_diagonalize",
                                   "complex_ghf_density", "complex_ghf_check"},
        "complex_ghf_energy_delta");
}

TEST(ComplexGHF, ForcesThrowsNamingTheMissingKernel)
{
    cpu::Frame frame = h2();
    cpu::scf::ComplexGHF ghf{cpu::scf::BasisSet::STO3G};
    try
    {
        ghf.calc_forces(frame);
        FAIL() << "forces returned";
    }
    catch (const std::runtime_error& err)
    {
        const std::string msg = err.what();
        EXPECT_NE(msg.find("complex_ghf_nuclear_forces"), std::string::npos);
    }
}

TEST(ComplexGHF, CalcEnergyOfAWrappedMoleculeEqualsTheWholeOne)
{
    cpu::Frame molecule = h2();
    molecule.span(kAtom_x)[1] = 0.2;
    cpu::scf::ComplexGHF ghf{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80, true};
    atv_test::expect_wrap_changes_nothing(molecule, [&](cpu::Frame& f) { ghf.calc_energy(f); }, 1e-7);
}

TEST(ComplexGHF, ConstructorRejectsInvalidResidualTolerance)
{
    for (const double value :
         {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW((cpu::scf::ComplexGHF{cpu::scf::BasisSet::STO3G, 0, 1e-10, 80, true, value}),
                     std::invalid_argument);
    }
}
