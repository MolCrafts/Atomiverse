/// @file tests/cuda/scf/test_rhf.cu
/// @brief `cuda::scf::RHF`: method probes, gradient toggle, the device
///        force coverage guard, and energy / forces of the method nested in a
///        `real`-unit run against the CPU RHF.

#ifdef ATV_HAS_HF

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/scf/rhf.cuh"
#ifdef ATV_HAS_EVALUATE
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "cuda/open_space_helpers.h"
#endif

using namespace ATV;

namespace
{

// Water (Å) — same geometry as CPU SCF H2O pins.
cpu::Frame make_h2o()
{
    cpu::Frame frame(3);
    frame.span(kAtom_atomic_number)[0] = 8;
    frame.span(kAtom_x)[0] = double(0);
    frame.span(kAtom_y)[0] = double(0);
    frame.span(kAtom_z)[0] = double(0.1173);
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_x)[1] = double(0);
    frame.span(kAtom_y)[1] = double(0.7572);
    frame.span(kAtom_z)[1] = double(-0.4692);
    frame.span(kAtom_atomic_number)[2] = 1;
    frame.span(kAtom_x)[2] = double(0);
    frame.span(kAtom_y)[2] = double(-0.7572);
    frame.span(kAtom_z)[2] = double(-0.4692);
    frame.span(kAtom_mass)[0] = double(15.999);
    frame.span(kAtom_mass)[1] = double(1.008);
    frame.span(kAtom_mass)[2] = double(1.008);
    frame.box = cpu::Box::cubic(100.0);
    return frame;
}

} // anonymous namespace

#ifndef ATV_GPU_HIP
TEST(RHF, PolarizabilityRejectsEmptyVirtualSpace)
{
    auto frame = make_h2o();
    cuda::scf::RHF method{cpu::scf::BasisSet::STO3G, -4};
    EXPECT_THROW(method.polarizability(frame), std::invalid_argument);
    EXPECT_THROW(method.energy(), std::logic_error);
}
#endif

// Nested (set_evaluator / on(phase).add) budget is the SCF iteration cap.
TEST(RHF, DefaultBudgetIsMaxIter)
{
    cuda::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    EXPECT_EQ(rhf.default_budget(), rhf.max_iter());
}

TEST(RHF, ProvidesEnergyReturnsTrue)
{
    cuda::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    EXPECT_TRUE(rhf.provides_energy());
}

TEST(RHF, SetComputeForceTogglesComputeForce)
{
    cuda::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    EXPECT_TRUE(rhf.compute_force());
    rhf.set_compute_force(false);
    EXPECT_FALSE(rhf.compute_force());
    rhf.set_compute_force(true);
    EXPECT_TRUE(rhf.compute_force());
}

TEST(RHF, RunRejectsSphericalLowdinBeforeIteration)
{
    auto frame = make_h2o();
    cuda::scf::RHF rhf{cpu::scf::BasisSet::Def2SVP};
    rhf.set_compute_force(false);
    rhf.set_lowdin();
    try
    {
        rhf.calc_energy(frame);
        FAIL() << "expected rejection of spherical AO map";
    }
    catch (const std::invalid_argument& e)
    {
        EXPECT_NE(std::string(e.what()).find("lowdin"), std::string::npos);
    }
    EXPECT_THROW(rhf.result_handle(), std::logic_error);
}

TEST(RHF, RunRejectsOddElectronCount)
{
    auto frame = make_h2o();
    cuda::scf::RHF rhf{cpu::scf::BasisSet::STO3G, 1};
    EXPECT_THROW(rhf.calc_energy(frame), std::invalid_argument);
}

TEST(RHF, RunThrowsWithoutConvergence)
{
    auto frame = make_h2o();
    cuda::scf::RHF rhf{cpu::scf::BasisSet::STO3G, 0, 1e-9, 2};
    EXPECT_THROW(rhf.calc_energy(frame), std::runtime_error);
    EXPECT_THROW(rhf.calc_forces(frame), std::runtime_error);
    EXPECT_THROW(rhf.energy(), std::logic_error);
}

TEST(RHF, ForcesRejectsUnsupportedEcp)
{
    auto frame = make_h2o();
    frame.span(kAtom_atomic_number)[0] = 53;
    for (auto basis : {cpu::scf::BasisSet::Def2TZVPPD, cpu::scf::BasisSet::Def2TZVPPDCartesian})
    {
        cuda::scf::RHF rhf{basis};
        try
        {
            (void)rhf.calc_forces(frame);
            FAIL() << "expected invalid_argument for def2-ECP device forces";
        }
        catch (const std::invalid_argument& e)
        {
            EXPECT_NE(std::string(e.what()).find("def2-ECP"), std::string::npos);
        }
    }
}

#ifdef ATV_HAS_EVALUATE
// Nested in a `real`-unit Evaluate, the method runs in electronic units behind
// the nested slot's unit boundary (it declares `uses_electronic_frame()`) and
// publishes energy and forces in run units. The device method refuses an
// unconverged result, so it runs to convergence: two basis functions whose
// orbitals are fixed by symmetry.
// PySCF 2.15.1 RHF, H 0 0 0; H 0.8 0 0 [Å], sto-3g, conv_tol 1e-14;
// 1 Ha = 27.211386245988 eV, 1 Bohr = 0.52917721092 Å.
TEST(RHF, RunNestedInRealUnitsMatchesPySCFEnergyAndForces)
{
    constexpr double energy = -30.227779227245; // [eV]
    constexpr double force = 3.794071650809;    // on atom 0, along x [eV/Å]
    cpu::Frame reference(2);
    units::annotate(reference, "electronic");
    reference.span(kAtom_x)[1] = .8;
    for (int i = 0; i < 2; ++i)
    {
        reference.span(kAtom_mass)[i] = 1.008;
        reference.span(kAtom_atomic_number)[i] = 1;
    }
    reference.box = cpu::Box::cubic(20.);
    auto work = units::convert(reference, "real");
    cuda::Evaluate evaluation;
    evaluation.set_units("real");
    cuda::scf::RHF method{cpu::scf::BasisSet::STO3G};
    method.set_units("real");
    evaluation.on(evaluate::Phase::evaluate).add(std::move(method));
    evaluation.build();
    evaluation.run(work);
    auto result = units::convert(work, "electronic");
    EXPECT_NEAR(result.meta.get(kEnergy), energy, 1.e-7);
    EXPECT_NEAR(result.span(kAtom_fx)[0], force, 1.e-6);
    EXPECT_NEAR(result.span(kAtom_fx)[1], -force, 1.e-6);
}

TEST(RHF, RunNestedThrowsWithoutConvergence)
{
    auto frame = make_h2o();
    cuda::Evaluate evaluation;
    evaluation.set_units("metal");
    evaluation.set_evaluator(cuda::scf::RHF{cpu::scf::BasisSet::STO3G, 0, 1e-9, 2});
    evaluation.build();
    EXPECT_THROW(evaluation.run(frame), std::runtime_error);
}

TEST(RHF, RunNestedKeepsAMoleculeAcrossTheCellFaceWhole)
{
    atv_test::check_molecule_across_face(
        [](cuda::Evaluate& eval) { eval.set_evaluator(cuda::scf::RHF{cpu::scf::BasisSet::STO3G}); });
}

#endif // ATV_HAS_EVALUATE

#endif // ATV_HAS_HF
