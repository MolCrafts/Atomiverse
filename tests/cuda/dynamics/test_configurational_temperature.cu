/// @file tests/cuda/dynamics/test_configurational_temperature.cu
/// @brief Unit tests of `cuda::ConfigurationalTemperature`
///        (cuda/dynamics/configurational_temperature.cuh) on the molten-NaCl
///        model, sampled after one 1e-9 ps velocity-Verlet step as in
///        production: the curvature every term set supplies (per-atom H·F,
///        Laplacian and Laplacian gradient) and the sums N, D and T_C match
///        the CPU observer, and an applied field is excluded.
#include <gtest/gtest.h>

#include "atomiverse/cuda/dynamics/configurational_temperature.cuh"
#include "cuda/dynamics/nacl_parity.h"

using namespace nacl_parity;

// Born, Born with the tail, the Ewald pair, and the full driven model.
TEST(ConfigurationalTemperature, LaunchMatchesCpuCurvatureAndTemperature) {
    const struct {
        const char* name;
        Terms terms;
    } sets[] = {{"Born", {true, false, false, 0.0}},
                {"BornTail", {true, false, true, 0.0}},
                {"Ewald", {false, true, false, 0.0}},
                {"DrivenMelt", {true, true, true, 0.5}}};
    for (const auto& set : sets) {
        SCOPED_TRACE(set.name);
        expect_curvature_matches_cpu(set.terms);
    }
}

// The field is applied work, not interaction energy: with it on, the force
// the temperature uses is the frame force minus q E, so N and T_C1 are
// those of the undriven melt while the frame force is not.
TEST(ConfigurationalTemperature, LaunchExcludesAppliedFieldFromTemperature) {
    const Evaluation free = evaluate_cuda({true, true, false, 0.0});
    const Evaluation driven = evaluate_cuda({true, true, false, 0.5});
    const auto f0 = atoms(free.frame);
    const auto f1 = atoms(driven.frame);
    EXPECT_GT(worst(f1, f0, &Atom::f, "force"), 1e-3)
        << "the field did not act on the frame force";
    EXPECT_NEAR(driven.force_sq, free.force_sq, kTermTol * free.force_sq);
    EXPECT_NEAR(driven.laplacian, free.laplacian,
                kTermTol * std::abs(free.laplacian));
}
