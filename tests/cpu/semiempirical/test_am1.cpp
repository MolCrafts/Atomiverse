/// @file tests/cpu/semiempirical/test_am1.cpp
/// @brief Unit tests of `cpu::semiempirical::AM1`
///        (cpu/semiempirical/am1.h): `build()` and `calc_forces()` normalise
///        the frame geometry to the electronic unit style before validation,
///        so every unit style gives the native energy and forces.
///        The shared NDDO driver behaviour is in test_nddo_method.cpp.

#include <initializer_list>
#include <numeric>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/units/frame.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;

namespace
{

/// H2 at 0.74 in the electronic unit style.
cpu::Frame make_native_h2()
{
    cpu::Frame native(2);
    units::annotate(native, "electronic");
    native.span(kAtom_x)[1] = .74;
    native.span(kAtom_atomic_number)[0] = native.span(kAtom_atomic_number)[1] = 1;
    native.box = cpu::Box::cubic(20.);
    return native;
}

} // namespace

TEST(AM1, BuildAcceptsNonElectronicUnits)
{
    const cpu::Frame native = make_native_h2();
    for (const auto* style : {"real", "si", "electron"})
    {
        SCOPED_TRACE(style);
        auto work = units::convert(native, style);
        cpu::semiempirical::AM1 method;
        EXPECT_NO_THROW(method.build(work));
    }
}

TEST(AM1, BuildRejectsElementsWithoutSqmOverlap)
{
    auto frame = make_native_h2();
    frame.span(kAtom_atomic_number)[0] = 9;
    cpu::semiempirical::AM1 method(0, 1, /*sto6g=*/true);
    EXPECT_THROW(method.build(frame), std::invalid_argument);
}

TEST(AM1, ForcesMatchAcrossUnitStyles)
{
    cpu::Frame native = make_native_h2();
    cpu::semiempirical::AM1 reference;
    reference.calc_forces(native);
    for (const auto* style : {"real", "si", "electron"})
    {
        SCOPED_TRACE(style);
        auto work = units::convert(native, style);
        cpu::semiempirical::AM1 method;
        method.build(work);
        method.calc_forces(work);
        auto result = units::convert(work, "electronic");
        EXPECT_NEAR(result.meta.get(kEnergy), native.meta.get(kEnergy), 1.e-8);
        EXPECT_NEAR(result.span(kAtom_fx)[0], native.span(kAtom_fx)[0], 1.e-7);
    }
}

TEST(AM1, RunNestedErasedAcceptsTripletWithEmptyBetaSpace)
{
    auto frame = make_native_h2();
    cpu::semiempirical::AM1 method(0, 3);
    cpu::NeighborList<> provider(2.0, 0.3);
    cpu::FramePairs rows(frame, provider);
    EXPECT_GT(method.run_nested_erased(rows.context().runtime, frame, -1), 0);
    EXPECT_TRUE(method.has_density());
    EXPECT_EQ(method.system().n_alpha, 2);
    EXPECT_EQ(method.system().n_beta, 0);
}

// OpenMOPAC 23.2.5, b8e7e3a61c:tools/tb_oracle/inputs/mopac/uhf-23.2.5/pins.json.
// AM1 UHF DOUBLET/TRIPLET 1SCF GRADIENTS XYZ AUX(PRECISION=9) PRECISE SCFCRT=1.D-12 DISP.
// Z, xyz [Angstrom], Mulliken charge [e], signed force [eV/Angstrom].
TEST(AM1, RunNestedErasedPublishesOpenShellResultsAndRecoversAfterFailure)
{
    struct Atom
    {
        int atomic_number;
        double x, y, z, charge, fx, fy, fz;
    };
    const auto check = [](int alpha, int beta, double energy_ev, double heat_kcal_mol,
                          std::initializer_list<Atom> atoms) {
        SCOPED_TRACE(testing::Message() << "energy [eV] " << energy_ev);
        cpu::Frame frame(static_cast<int>(atoms.size()));
        units::annotate(frame, "metal");
        frame.box = cpu::Box::cubic(20.);
        int i = 0;
        for (const auto& atom : atoms)
        {
            frame.span(kAtom_atomic_number)[i] = atom.atomic_number;
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_x)[i] = static_cast<StorageReal>(atom.x);
            frame.span(kAtom_y)[i] = static_cast<StorageReal>(atom.y);
            frame.span(kAtom_z)[i] = static_cast<StorageReal>(atom.z);
            ++i;
        }

        cpu::semiempirical::AM1 method(0, alpha - beta + 1);
        method.set_convergence(1e-10, 1e-12);
        cpu::Evaluate driver;
        driver.set_units("metal");
        driver.set_neighbor(cpu::NeighborList<>{3.0, 0.3});
        driver.set_evaluator_ref(method);
        const auto evaluate = [&] {
            driver.run(frame);
            const auto& result = method.last_result();
            ASSERT_TRUE(result.converged);
            EXPECT_TRUE(method.has_density());
            EXPECT_EQ(std::accumulate(result.alpha_occupations.begin(), result.alpha_occupations.end(), 0.), alpha);
            EXPECT_EQ(std::accumulate(result.beta_occupations.begin(), result.beta_occupations.end(), 0.), beta);
            EXPECT_NEAR(frame.meta.get(kEnergy), energy_ev, 1e-6);
            EXPECT_NEAR(result.total_energy_ev, energy_ev, 1e-6);
            EXPECT_NEAR(result.heat_of_formation_kcal_mol, heat_kcal_mol, 1e-5);
            for (int row = 0; row < frame.nlocal(); ++row)
            {
                const auto tag = frame.span(kAtom_tag)[row];
                ASSERT_GE(tag, 1);
                ASSERT_LE(tag, frame.nlocal());
                const auto& atom = atoms.begin()[tag - 1];
                EXPECT_NEAR(frame.span(kAtom_charge)[row], atom.charge, 1e-7);
                EXPECT_NEAR(frame.span(kAtom_fx)[row], atom.fx, 1e-5);
                EXPECT_NEAR(frame.span(kAtom_fy)[row], atom.fy, 1e-5);
                EXPECT_NEAR(frame.span(kAtom_fz)[row], atom.fz, 1e-5);
            }
        };
        evaluate();
        ASSERT_GT(method.last_scc_iterations(), 2);
        method.set_max_iter(2);
        evaluate();
        auto displaced = frame;
        displaced.span(kAtom_x)[1] += 0.1;
        EXPECT_THROW(driver.run(displaced), std::runtime_error);
        EXPECT_FALSE(method.last_result().converged);
        EXPECT_TRUE(method.has_density());
        evaluate();
    };
    check(4, 3, -167.8792511104051, 30.3104417709242,
          {{6, 0.01, -0.02, 0.03, -0.30805535040835, -0.89381926386, 0.14811138435, -0.12511438626},
           {1, 1.07, 0.14, -0.09, 0.10358297042622, 0.22567561401, 0.03350546527, 0.04296015170},
           {1, -0.67, 0.84, 0.19, 0.10234415878152, 0.47778196467, -0.57211143382, -0.04239359677},
           {1, -0.42, -1.02, -0.12, 0.10212822120061, 0.19036168507, 0.39049458473, 0.12454783134}});
    check(4, 3, -232.9428918799368, 38.6624339804248,
          {{7, 0.02, -0.03, 0.07, -0.19918788080329, 0.05765229830, 1.50851070763, 0.02758082921},
           {1, 0.96, 0.28, -0.17, 0.09919819825718, -0.84423557092, -0.27847807749, 0.21554782364},
           {1, -0.53, 0.83, 0.24, 0.09998968254611, 0.78658327265, -1.23003262950, -0.24312865285}});
    check(4, 2, -152.00727605203224, 81.417031533746,
          {{6, 0.03, 0.01, -0.06, -0.24851661769275, 0.33977412983, 1.93847786938, 0.47024064281},
           {1, 1.09, 0.21, -0.19, 0.12419103714702, -0.45683018898, -0.80650471614, -0.14069836500},
           {1, -0.72, 0.74, 0.27, 0.12432558054573, 0.11705605883, -1.13197315268, -0.32954227781}});
}

TEST(AM1, RunNestedErasedDiscardsBothSpinsOfRejectedLineSearchTrial)
{
    auto frame = atv_test::semiempirical::make_water();
    frame.span(kAtom_atomic_number)[0] = 7;
    units::annotate(frame, "electronic");
    auto positions = frame;
    positions.box = {};
    cpu::NeighborList<> provider(2.0, 0.3);
    cpu::FramePairs rows(positions, provider);
    cpu::Runtime runtime;
    runtime.init();
    runtime.set_frame(frame);
    auto& context = runtime.context();
    context.md.full_pair_list = rows.context().runtime.md.full_pair_list;
    // The SCF borrows the parent's list. Loading it as the root plan
    // would reset the neighbor bindings on the first iteration.
    cpu::semiempirical::AM1 method(0, 2);
    method.build_on(runtime);
    auto& history = runtime.evaluation_transaction();
    {
        EvaluationTransaction::Scope step(history);
        EXPECT_GT(method.run_nested_erased(context, frame, -1), 2);
        EXPECT_FALSE(method.has_density());
        step.accept();
    }
    EXPECT_TRUE(method.has_density());
    const auto original = frame.span(kAtom_x)[1];
    {
        EvaluationTransaction::Scope step(history);
        context.exec.trial_evaluation = context.opt.line_search_trial = true;
        frame.span(kAtom_x)[1] = 1.06;
        EXPECT_GT(method.run_nested_erased(context, frame, -1), 2);
        EXPECT_FALSE(history.empty());
        // The trial converged, but the parent rejects the displacement.
    }
    context.exec.trial_evaluation = context.opt.line_search_trial = false;
    frame.span(kAtom_x)[1] = original;
    // Only the accepted alpha and beta projectors converge within two iterations.
    EXPECT_LE(method.run_nested_erased(context, frame, 2), 2);
    EXPECT_TRUE(method.last_result().converged);
    method.destroy_on(runtime);
}
