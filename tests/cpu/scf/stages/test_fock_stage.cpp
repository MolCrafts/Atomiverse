/// @file tests/cpu/scf/stages/test_fock_stage.cpp
/// @brief Unit tests of `cpu::scf::FockStage` (cpu/scf/stages/fock_stage.h):
///        its launch() reproduces `internal::HamiltonianBuilder`
///        bit-identically on a fixed single-step H2/STO-3G input (HF and KS
///        branches, never a self-consistency loop), its default binding, and
///        the `ctx.at(scf::Phase::fock)` self-guard.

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

#include "atomiverse/cpu/scf/internal/density_builder.h"
#include "atomiverse/cpu/scf/internal/eigen_solver.h"
#include "atomiverse/cpu/scf/internal/hamiltonian_builder.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/scf_types.h"

#include "atomiverse/cpu/scf/stages/fock_stage.h"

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
using cpu::scf::internal::DensityBuilder;
using cpu::scf::internal::EigenSolver;
using cpu::scf::internal::FockResult;
using cpu::scf::internal::HamiltonianBuilder;

// Structural contract of the stage under test.
static_assert(std::is_base_of_v<cpu::Component, cpu::scf::FockStage>, "FockStage is a Component");

namespace
{

/// @brief H2 at 0.74 Å, STO-3G-scale (2 basis fns, 2 electrons) — the smallest
///        Fock-build input; never solved to self-consistency here.
cpu::Frame make_h2_frame()
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_x)[1] = 0.74;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_z)[1] = 0.0;
    f.span(kAtom_atomic_number)[0] = 1; // Z = 1
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_mass)[0] = 1.008;
    f.span(kAtom_mass)[1] = 1.008;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(20.0);
    return f;
}

} // namespace

TEST(FockStage, LaunchReproducesHamiltonianBuilderForRestrictedHf)
{
    cpu::Frame h2 = make_h2_frame();
    cpu::scf::internal::IntegralWorkspace ints{h2, cpu::scf::BasisSet::STO3G};

    // A nonzero density (core guess) so J/K actually contribute.
    RealMatrix S = ints.S;
    RealMatrix Hcore = ints.Hcore;
    EigenSolver es;
    auto [eig0, C0] = es.step(Hcore, S);
    DensityBuilder db;
    RealMatrix P = db.step(C0, ints.n_occ(), ints.n_basis, 2.0);

    // Oracle: the surviving discrete prepare/step entries, called with the same
    // parameters the FockStage ctor forwards. The discrete and (retired) config
    // entries share one private core, so this is bit-identical by construction.
    HamiltonianBuilder hb;
    hb.prepare(ints, /*is_hf=*/true, cpu::xc::XCType::LSDA, -1.0, cpu::scf::GridLevel::SG0,
               /*n_radial=*/50, /*n_angular=*/110, /*fixed_grid=*/nullptr);
    FockResult ref = hb.step(ints, /*restricted=*/true, P, P);

    // Under test: the config-free discrete FockStage on the same P.
    RealMatrix F_a;
    RealMatrix F_b;
    RealMatrix J;
    double e_xc = -123.0;
    double e_exact = -123.0;
    double int_na = -123.0;
    double int_nb = -123.0;
    cpu::scf::FockStage fock(
        /*restricted=*/true, /*is_hf=*/true, cpu::xc::XCType::LSDA, cpu::scf::GridLevel::SG0, /*n_radial=*/50,
        /*n_angular=*/110,
        /*hybrid_alpha_override=*/-1.0, /*fixed_grid=*/nullptr, ints, P, P, F_a, F_b, J, e_xc, e_exact, int_na, int_nb);

    cpu::Context rt;
    cpu::BuildContext bc{rt, h2};
    fock.build(bc);
    auto lc = at_stage(rt, h2, scf::Phase::fock);
    fock.launch(lc);

    EXPECT_TRUE(MatBitEqual(F_a, ref.F_alpha));
    EXPECT_TRUE(MatBitEqual(F_b, ref.F_beta));
    EXPECT_TRUE(MatBitEqual(J, ref.J));
    EXPECT_TRUE(ScalarBitEqual(e_xc, ref.E_xc_grid));
    EXPECT_TRUE(ScalarBitEqual(e_exact, ref.E_exact_exchange));
    EXPECT_TRUE(ScalarBitEqual(int_na, ref.int_n_alpha));
    EXPECT_TRUE(ScalarBitEqual(int_nb, ref.int_n_beta));
}

TEST(FockStage, LaunchReproducesHamiltonianBuilderForRestrictedKs)
{
    cpu::Frame h2 = make_h2_frame();
    cpu::scf::internal::IntegralWorkspace ints{h2, cpu::scf::BasisSet::STO3G};

    RealMatrix S = ints.S;
    RealMatrix Hcore = ints.Hcore;
    EigenSolver es;
    auto [eig0, C0] = es.step(Hcore, S);
    DensityBuilder db;
    RealMatrix P = db.step(C0, ints.n_occ(), ints.n_basis, 2.0);

    // Oracle: the surviving discrete prepare/step entries with the SG0 grid, the
    // same parameters the FockStage ctor forwards. The discrete and (retired) KS
    // config entries share one private core, so this is bit-identical.
    HamiltonianBuilder hb;
    hb.prepare(ints, /*is_hf=*/false, cpu::xc::XCType::LSDA, -1.0, cpu::scf::GridLevel::SG0,
               /*n_radial=*/50, /*n_angular=*/110, /*fixed_grid=*/nullptr);
    FockResult ref = hb.step(ints, /*restricted=*/true, P, P);

    RealMatrix F_a;
    RealMatrix F_b;
    RealMatrix J;
    double e_xc = 0;
    double e_exact = 0;
    double int_na = 0;
    double int_nb = 0;
    cpu::scf::FockStage fock(
        /*restricted=*/true, /*is_hf=*/false, cpu::xc::XCType::LSDA, cpu::scf::GridLevel::SG0, /*n_radial=*/50,
        /*n_angular=*/110,
        /*hybrid_alpha_override=*/-1.0, /*fixed_grid=*/nullptr, ints, P, P, F_a, F_b, J, e_xc, e_exact, int_na, int_nb);

    cpu::Context rt;
    cpu::BuildContext bc{rt, h2};
    fock.build(bc);
    auto lc = at_stage(rt, h2, scf::Phase::fock);
    fock.launch(lc);

    EXPECT_TRUE(MatBitEqual(F_a, ref.F_alpha));
    EXPECT_TRUE(MatBitEqual(J, ref.J));
    EXPECT_TRUE(ScalarBitEqual(e_xc, ref.E_xc_grid));
    EXPECT_NE(ref.E_xc_grid, 0.0) << "KS branch must exercise a nonzero E_xc";
    EXPECT_TRUE(ScalarBitEqual(e_exact, ref.E_exact_exchange));
}

TEST(FockStage, DefaultBindingsDeclareFockPhaseOnly)
{
    cpu::Frame h2 = make_h2_frame();
    cpu::scf::internal::IntegralWorkspace ints{h2, cpu::scf::BasisSet::STO3G};
    RealMatrix S = ints.S;
    RealMatrix Hcore = ints.Hcore;
    EigenSolver es;
    auto [eig0, C0] = es.step(Hcore, S);
    DensityBuilder db;
    RealMatrix P = db.step(C0, ints.n_occ(), ints.n_basis, 2.0);

    RealMatrix F_a = xt::zeros<double>({2, 2});
    RealMatrix F_b;
    RealMatrix J;
    double e_xc = 0;
    double e_exact = 0;
    double int_na = 0;
    double int_nb = 0;
    cpu::scf::FockStage fock(true, true, cpu::xc::XCType::LSDA, cpu::scf::GridLevel::SG0, 50, 110, -1.0, nullptr, ints,
                             P, P, F_a, F_b, J, e_xc, e_exact, int_na, int_nb);

    // default_bindings() declares exactly the fock phase, via make_binding.
    auto bindings = fock.default_bindings();
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_EQ(bindings[0].kind, PhaseKind::SCF);
    EXPECT_EQ(bindings[0].phase, slot_of(scf::Phase::fock));
}

TEST(FockStage, LaunchSkipsWorkOutsideFockPhase)
{
    cpu::Frame h2 = make_h2_frame();
    cpu::scf::internal::IntegralWorkspace ints{h2, cpu::scf::BasisSet::STO3G};
    RealMatrix S = ints.S;
    RealMatrix Hcore = ints.Hcore;
    EigenSolver es;
    auto [eig0, C0] = es.step(Hcore, S);
    DensityBuilder db;
    RealMatrix P = db.step(C0, ints.n_occ(), ints.n_basis, 2.0);

    RealMatrix F_a = xt::zeros<double>({2, 2}); // sentinel
    RealMatrix F_b;
    RealMatrix J;
    double e_xc = 0;
    double e_exact = 0;
    double int_na = 0;
    double int_nb = 0;
    cpu::scf::FockStage fock(true, true, cpu::xc::XCType::LSDA, cpu::scf::GridLevel::SG0, 50, 110, -1.0, nullptr, ints,
                             P, P, F_a, F_b, J, e_xc, e_exact, int_na, int_nb);

    cpu::Context rt;
    cpu::BuildContext bc{rt, h2};
    fock.build(bc);

    // Wrong phase → the self-guard skips: the sentinel F stays untouched.
    auto wrong = at_stage(rt, h2, scf::Phase::diagonalize);
    fock.launch(wrong);
    EXPECT_TRUE(MatBitEqual(F_a, RealMatrix(xt::zeros<double>({2, 2}))))
        << "ctx.at(fock) must gate the work off any non-fock stage";

    // Right phase → F is filled.
    auto right = at_stage(rt, h2, scf::Phase::fock);
    fock.launch(right);
    EXPECT_GT(std::abs(F_a(0, 0)), 0.0);
}

#endif // ATV_HAS_HF
