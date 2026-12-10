/// @file tests/cpu/scf/stages/test_diagonalize_stage.cpp
/// @brief Unit tests of `cpu::scf::DiagonalizeStage`
///        (cpu/scf/stages/diagonalize_stage.h): its launch() reproduces the
///        closed `internal::EigenSolver` bit-identically (restricted,
///        unrestricted, and the orthogonal path when columns were dropped).

#ifdef ATV_HAS_HF

#include <cmath>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/frame/frame.h"

#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/grid.h"
#include "atomiverse/cpu/xc/xc_functional.h"

#include "atomiverse/cpu/scf/internal/eigen_solver.h"
#include "atomiverse/cpu/scf/internal/scf_types.h"

#include "atomiverse/cpu/scf/stages/diagonalize_stage.h"

#include "cpu/driver/driver_test_helpers.h"
#include "cpu/scf/stages/scf_stage_test_helpers.h"

using namespace ATV;
using atv_test::scf::at_stage;
using atv_test::scf::MatBitEqual;
using atv_test::scf::sample_S;
using atv_test::scf::sample_X;
using atv_test::scf::ScalarBitEqual;
using atv_test::scf::sym2;
using atv_test::scf::VecBitEqual;
using cpu::scf::RealMatrix;
using cpu::scf::RealVector;
using cpu::scf::internal::EigenSolver;

// Structural contract of the stage under test.
static_assert(std::is_base_of_v<cpu::Component, cpu::scf::DiagonalizeStage>,
              "DiagonalizeStage is a Component");
static_assert(!std::is_base_of_v<cpu::Component, EigenSolver>,
              "EigenSolver stays a closed numeric kernel, not a Component");

namespace {

// SOSCF wiring stand-in: soscf disabled, keeping every path bit-identical to
// the plain EigenSolver.
const bool kNoSoscf = false;

} // namespace

TEST(DiagonalizeStage, LaunchReproducesEigenSolverStepRestricted) {
    RealMatrix F = sym2(2.0, 0.3, 1.0);
    RealMatrix S = sample_S();
    RealMatrix X = sample_X(); // unused when n_dropped==0
    int n_dropped = 0;

    RealMatrix C_a, C_b;
    RealVector eig_a, eig_b;
    cpu::scf::DiagonalizeStage diag(/*restricted=*/true, F, F, S, X, n_dropped,
                                    C_a, C_b, eig_a, eig_b,
                                    /*soscf=*/nullptr, kNoSoscf);
    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();
    cpu::BuildContext bc{rt, fr};
    diag.build(bc);
    auto lc = at_stage(rt, fr, scf::Phase::diagonalize);
    diag.launch(lc);

    EigenSolver es;
    auto [eig_ref, C_ref] = es.step(F, S);
    EXPECT_TRUE(VecBitEqual(eig_a, eig_ref));
    EXPECT_TRUE(MatBitEqual(C_a, C_ref));
    // Restricted reuses the α result for β.
    EXPECT_TRUE(VecBitEqual(eig_b, eig_ref));
    EXPECT_TRUE(MatBitEqual(C_b, C_ref));
}

TEST(DiagonalizeStage, LaunchReproducesEigenSolverStepUnrestricted) {
    RealMatrix Fa = sym2(2.0, 0.3, 1.0);
    RealMatrix Fb = sym2(1.5, 0.1, 0.9);
    RealMatrix S = sample_S();
    RealMatrix X = sample_X();
    int n_dropped = 0;

    RealMatrix C_a, C_b;
    RealVector eig_a, eig_b;
    cpu::scf::DiagonalizeStage diag(/*restricted=*/false, Fa, Fb, S, X,
                                    n_dropped, C_a, C_b, eig_a, eig_b,
                                    /*soscf=*/nullptr, kNoSoscf);
    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();
    cpu::BuildContext bc{rt, fr};
    diag.build(bc);
    auto lc = at_stage(rt, fr, scf::Phase::diagonalize);
    diag.launch(lc);

    EigenSolver es;
    auto [ea_ref, Ca_ref] = es.step(Fa, S);
    auto [eb_ref, Cb_ref] = es.step(Fb, S);
    EXPECT_TRUE(VecBitEqual(eig_a, ea_ref));
    EXPECT_TRUE(MatBitEqual(C_a, Ca_ref));
    EXPECT_TRUE(VecBitEqual(eig_b, eb_ref));
    EXPECT_TRUE(MatBitEqual(C_b, Cb_ref));
}

TEST(DiagonalizeStage, LaunchUsesStepOrthogonalWhenColumnsDropped) {
    RealMatrix F = sym2(2.0, 0.3, 1.0);
    RealMatrix S = sample_S(); // unused on the orthogonal path
    RealMatrix X = sample_X(); // the (possibly rectangular) transform
    int n_dropped = 1;         // >0 ⇒ canonical-orthogonalization path

    RealMatrix C_a, C_b;
    RealVector eig_a, eig_b;
    cpu::scf::DiagonalizeStage diag(/*restricted=*/true, F, F, S, X, n_dropped,
                                    C_a, C_b, eig_a, eig_b,
                                    /*soscf=*/nullptr, kNoSoscf);
    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();
    cpu::BuildContext bc{rt, fr};
    diag.build(bc);
    auto lc = at_stage(rt, fr, scf::Phase::diagonalize);
    diag.launch(lc);

    EigenSolver es;
    auto [eig_ref, C_ref] = es.step_orthogonal(F, X);
    EXPECT_TRUE(VecBitEqual(eig_a, eig_ref));
    EXPECT_TRUE(MatBitEqual(C_a, C_ref));
}

#endif // ATV_HAS_HF
