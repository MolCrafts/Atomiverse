/// @file tests/cpu/gpw/test_gpw_evaluator.cpp
/// @brief Unit tests of `cpu::gpw::GPWEvaluator` (cpu/gpw/gpw_evaluator.h):
///        the cell, MPI-replica and trial-evaluation guards of `build()` and
///        `launch()`, and the choice of the electronic propagators.
///
/// GPW carries the cell as three edge lengths and builds its lattice images
/// from them, so a sheared frame would be solved on `diag(h)` — a different
/// Bravais lattice.

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/electronic/car_parrinello.h"
#include "atomiverse/cpu/electronic/second_gen_cp.h"
#include "atomiverse/cpu/electronic/xl_bomd_force.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/gpw_evaluator.h"

using namespace ATV;

namespace
{

/// H2 in a cubic 12 Bohr cell — the cheapest frame GPW accepts.
cpu::Frame make_h2()
{
    cpu::Frame f(2);
    const double x[2] = {5.5 * units::kBohrInAngstrom, 6.5 * units::kBohrInAngstrom};
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_atomic_number)[i] = 1;
        f.span(kAtom_mass)[i] = 1.008;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_x)[i] = x[i];
        f.span(kAtom_y)[i] = 6.0 * units::kBohrInAngstrom;
        f.span(kAtom_z)[i] = 6.0 * units::kBohrInAngstrom;
    }
    f.box = cpu::Box::cubic(12.0 * units::kBohrInAngstrom);
    return f;
}

/// @param cutoff_ry Density-grid cutoff [Ry].
cpu::gpw::GPWEvaluator h2_eval(double cutoff_ry = 60.0)
{
    const cpu::gpw::Kind H{molrs::Element::H, cpu::gpw::GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
                           cpu::gpw::GthPotential(molrs::Element::H, "GTH-PADE-q1")};
    cpu::gpw::GpwDft dft{{H}, cutoff_ry, cpu::xc::XCType::PADE};
    dft.set_max_iter(1);
    dft.set_convergence(1e-6);
    dft.set_mixing(0.3);
    return cpu::gpw::GPWEvaluator(std::move(dft), /*compute_forces=*/false);
}

} // namespace

TEST(GPWEvaluator, BuildAcceptsOrthorhombicCell)
{
    auto frame = make_h2();
    auto eval = h2_eval();
    cpu::Context rt;
    cpu::BuildContext bc{rt, frame};
    EXPECT_NO_THROW(eval.build(bc));
}

TEST(GPWEvaluator, BuildRejectsUnsupportedD2Mount)
{
    auto frame = make_h2();
    auto eval = h2_eval();
    eval.method().set_dispersion(pw::D2{0.75, 16, {}});
    cpu::Context rt;
    EXPECT_THROW(eval.build({rt, frame}), std::invalid_argument);
}

TEST(GPWEvaluator, BuildRejectsShearedCell)
{
    auto frame = make_h2();
    Mat3 h = frame.box.cell();
    h(0, 1) = 1.0; // shear the a-vector into y
    frame.box.set_cell(h);

    auto eval = h2_eval();
    cpu::Context rt;
    cpu::BuildContext bc{rt, frame};
    try
    {
        eval.build(bc);
        FAIL() << "expected std::invalid_argument for a sheared cell";
    }
    catch (const std::invalid_argument& e)
    {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("orthorhombic"), std::string::npos) << msg;
        EXPECT_NE(msg.find("h(0,1)"), std::string::npos) << msg;
    }
}

TEST(GPWEvaluator, BuildRejectsIndependentMpiReplicas)
{
    cpu::Frame frame; // Guard must precede even method geometry validation.
    auto eval = h2_eval();
    cpu::Context context;
    context.exec.serial_on_replica = true;
    context.mpi_size = 2; // Runtime publishes the actual WORLD size here.
    cpu::BuildContext build{context, frame};
    try
    {
        eval.build(build);
        FAIL() << "independent replica execution was accepted";
    }
    catch (const std::runtime_error& error)
    {
        EXPECT_NE(std::string(error.what()).find("serial replicas"), std::string::npos);
    }
}

TEST(GPWEvaluator, BuildAcceptsSerialReplicaOnSingleProcess)
{
    // The explicit replica policy is supported on a single process.
    auto valid = make_h2();
    auto configured = h2_eval();
    cpu::Context context;
    context.exec.serial_on_replica = true;
    context.mpi_size = 1;
    cpu::BuildContext serial{context, valid};
    EXPECT_NO_THROW(configured.build(serial));
}

/// The variable-cell path is the reason a build-time-only guard is unsound:
/// TriclinicCellRelax and ParrinelloRahmanNPT write a general cell matrix back
/// to the Frame between launches.
TEST(GPWEvaluator, LaunchRejectsCellShearedAfterBuild)
{
    auto frame = make_h2();
    auto eval = h2_eval();
    cpu::Context rt;
    cpu::BuildContext bc{rt, frame};
    ASSERT_NO_THROW(eval.build(bc));

    Mat3 h = frame.box.cell();
    h(1, 2) = 0.5;
    frame.box.set_cell(h);

    EXPECT_THROW(eval.launch({rt, frame, 0, 0}), std::invalid_argument);
}

// The energy alone is wanted, as in a Monte Carlo step.
TEST(GPWEvaluator, LaunchRejectsUnconvergedScfWithoutWritingEnergy)
{
    auto frame = make_h2();
    frame.meta.get(kEnergy) = 0.25;
    auto eval = h2_eval(); // one SCF iteration
    cpu::Context context;
    cpu::BuildContext build{context, frame};
    eval.build(build);
    try
    {
        eval.launch({context, frame, 0, 0});
        FAIL() << "an unconverged energy reached the frame";
    }
    catch (const std::runtime_error& error)
    {
        EXPECT_NE(std::string(error.what()).find("did not converge"), std::string::npos);
    }
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 0.25);
}

TEST(GPWEvaluator, LaunchRejectsIndependentMpiReplicas)
{
    cpu::Frame frame; // Guard must precede even method geometry validation.
    auto eval = h2_eval();
    cpu::Context context;
    context.exec.serial_on_replica = true;
    context.mpi_size = 2; // Runtime publishes the actual WORLD size here.
    cpu::LaunchContext launch{context, frame, 0, 0};
    try
    {
        eval.launch(launch);
        FAIL() << "independent replica launch was accepted";
    }
    catch (const std::runtime_error& error)
    {
        EXPECT_NE(std::string(error.what()).find("serial replicas"), std::string::npos);
    }
}

/// The refusal lives in `GPWEvaluator::launch`; the three wrappers below are
/// the only way to switch the propagating / shadow modes on, and each
/// forwards its `launch()` to the evaluator it owns.
TEST(GPWEvaluator, LaunchRejectsTrialEvaluationInPropagatingModes)
{
    cpu::Frame frame(0); // refusal precedes geometry/SCF construction
    cpu::Context ctx;
    ctx.exec.trial_evaluation = true;
    cpu::electronic::CarParrinello cp(h2_eval(), 400.0);
    cpu::electronic::SecondGenCp second(h2_eval());
    cpu::electronic::XlBomdForce shadow(h2_eval(), 5, cpu::electronic::XlBomdLinearized{});
    EXPECT_THROW(cp.launch({ctx, frame, 0, 0}), std::runtime_error);
    EXPECT_THROW(second.launch({ctx, frame, 0, 0}), std::runtime_error);
    EXPECT_THROW(shadow.launch({ctx, frame, 0, 0}), std::runtime_error);
}

// One explicit k point away from Γ needs complex orbitals like a mesh.
TEST(GPWEvaluator, LaunchPropagatesOrbitalsOfExplicitKPoint)
{
    auto frame = make_h2();
    auto eval = h2_eval();
    eval.method().set_max_iter(40);
    eval.method().set_k_points(electronic::KPointList{{{0.1, 0.0, 0.0}}, {1.0}});
    cpu::electronic::CarParrinello cp(std::move(eval), 400.0);
    cp.method().set_timestep(0.05);
    cpu::Context context;
    cp.build({context, frame});
    cp.launch({context, frame, 0, 0});
    const double seed = cp.method().last_energy_hartree();
    cp.launch({context, frame, 0, 1});
    EXPECT_EQ(cp.method().last_result().iterations, 0);
    EXPECT_NEAR(cp.method().last_energy_hartree(), seed, 1e-6);
    EXPECT_GT(cp.method().last_electronic_ke_ev(), 0.0);
}

// The electronic step is in fs in every unit style, also behind the wrapper.
TEST(GPWEvaluator, TimestepInFemtosecondsHoldsBehindCarParrinello)
{
    cpu::electronic::CarParrinello cp(h2_eval(), 400.0);
    cpu::Component& component = cp;
    ASSERT_NE(component.as_timestep_consumer(), nullptr);
    EXPECT_TRUE(component.as_timestep_consumer()->timestep_in_femtoseconds());
}

// A corrector with one iteration is not converged. Its density still gives the
// forces of a closed shell at k points, near those of the converged start.
TEST(GPWEvaluator, LaunchGivesClosedShellCorrectorForcesAtKPoints)
{
    auto frame = make_h2();
    auto energy = h2_eval();
    energy.method().set_max_iter(40);
    energy.method().set_k_points(electronic::KPointList{{{0.1, 0.0, 0.0}}, {1.0}});
    cpu::electronic::SecondGenCp second(cpu::gpw::GPWEvaluator(std::move(energy.method()), /*compute_forces=*/true),
                                        /*aspc_k=*/0,
                                        /*corrector_max_iter=*/1);
    cpu::Context context;
    second.build({context, frame});
    second.launch({context, frame, 0, 0});
    const double converged = frame.span(kAtom_fx)[0];
    ASSERT_GT(std::abs(converged), 0.1);
    // The predictor of order 0 needs two densities.
    second.launch({context, frame, 0, 1});
    frame.span(kAtom_x)[1] += 1e-3;
    frame.span(kAtom_fx)[0] = 0.0;
    second.launch({context, frame, 0, 2});
    ASSERT_EQ(second.last_result().iterations, 1);
    ASSERT_FALSE(second.last_result().converged);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], converged, 0.05 * std::abs(converged));
}

// Both spins of a singlet fill the same orbital at each k point.
TEST(GPWEvaluator, LaunchGivesZeroSpinOfSingletAtKPoints)
{
    auto frame = make_h2();
    auto eval = h2_eval();
    eval.method().set_max_iter(40);
    eval.method().set_spin(1, 1);
    eval.method().set_k_points(electronic::KPointList{{{0.1, 0.0, 0.0}}, {1.0}});
    cpu::Context context;
    eval.build({context, frame});
    eval.launch({context, frame, 0, 0});
    EXPECT_NEAR(eval.last_s2(), 0.0, 1e-9);
}
