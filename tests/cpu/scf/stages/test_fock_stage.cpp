/// @file tests/cpu/scf/stages/test_fock_stage.cpp
/// @brief Unit tests of `cpu::scf::FockStage` (cpu/scf/stages/fock_stage.h):
///        its launch() reproduces `internal::HamiltonianBuilder`
///        bit-identically on a fixed single-step H2/STO-3G input (HF and KS
///        branches, never a self-consistency loop), its default binding, and
///        the `ctx.at(scf::Phase::fock)` self-guard.

#ifdef ATV_HAS_HF

#include <cmath>
#include <numbers>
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

#include "atomiverse/cpu/scf/stages/fock_stage.h"

#include "cpu/driver/driver_test_helpers.h"
#include "cpu/scf/stages/scf_stage_test_helpers.h"
#include "support/reference.h"

using namespace ATV;
using atv_test::scf::at_stage;
using atv_test::scf::MatBitEqual;
using atv_test::scf::ScalarBitEqual;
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

    // Oracle: the prepare/step entries called with the parameters the FockStage ctor
    // forwards, so the results are bit-identical.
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

    // Oracle: the prepare/step entries with the SG0 grid, called with the parameters
    // the FockStage ctor forwards, so the results are bit-identical.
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

// PySCF 2.15.1, GHF.get_jk(hermi=0), Cartesian 6-31G, direct_scf_tol=1e-13.
// gto.mole.NORMALIZE_GTO=False retains the tabulated contractions.
// Two equilateral H3 triangles (1.4 Å) 40 Å apart. D = XX^T/8 with rows
// (cos(.37i),sin(.49i),cos(.83i)), i=1..24. The off-diagonal spin blocks
// are transposes, individually nonsymmetric, and couple both fragments.
TEST(FockStage, LaunchCorrectsOnlySpinSummedCoulombInGeneralizedFock)
{
    using namespace cpu::scf;
    cpu::Frame frame(6);
    frame.box = cpu::Box::cubic(200);
    for (int i = 0; i < 6; ++i)
    {
        const int fragment = i / 3;
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = i % 3 == 2 ? 0.7 : 1.4 * (i % 3);
        frame.span(kAtom_y)[i] = i % 3 == 2 ? 0.7 * std::numbers::sqrt3 : 0;
        frame.span(kAtom_z)[i] = 40.0 * fragment;
    }
    cpu::scf::internal::IntegralWorkspace ints(frame, BasisSet::Pople631G, 0, false);
    RealMatrix input;
    RealMatrix ref_j;
    RealMatrix ref_k;
    atv_test::Reference pin("ghf_cfmm");
    pin(input, ref_j, ref_k);
    const RealMatrix h = DensityBuilder::spinor_embed(ints.Hcore);
    ASSERT_EQ(input.shape(), h.shape());
    cpu::Context rt;
    cpu::BuildContext bc{rt, frame};
    auto lc = at_stage(rt, frame, ATV::scf::Phase::fock);
    for (double memory : {0.0, 4000.0})
    {
        RealMatrix density = input;
        RealMatrix fa;
        RealMatrix fb;
        RealMatrix j;
        double grid = 0;
        double ex = 0;
        double na = 0;
        double nb = 0;
        double solvent = 0;
        double pcm = 0;
        FockStage stage(true, true, cpu::xc::XCType::LSDA, GridLevel::SG0, 0, 0, -1, nullptr, ints, density, density,
                        fa, fb, j, grid, ex, na, nb, RI::None, AuxBasis::Def2JKFIT, true, nullptr, solvent, pcm,
                        Coulomb::CFMM, 10, 1e-9, nullptr, memory);
        stage.build(bc);
        for (double scale : {1.0, 0.625})
        {
            density = scale * input;
            stage.launch(lc);
            const RealMatrix k = h + j - fa;
            EXPECT_LE(xt::amax(xt::abs(j - scale * ref_j))(), 1e-8);
            EXPECT_LE(xt::amax(xt::abs(k - scale * ref_k))(), 1e-10);
        }
        const RealMatrix high_order = j;
        FockStage monopole(true, true, cpu::xc::XCType::LSDA, GridLevel::SG0, 0, 0, -1, nullptr, ints, density, density,
                           fa, fb, j, grid, ex, na, nb, RI::None, AuxBasis::Def2JKFIT, true, nullptr, solvent, pcm,
                           Coulomb::CFMM, 0, 1e-9, nullptr, memory);
        monopole.build(bc);
        monopole.launch(lc);
        EXPECT_GT(xt::amax(xt::abs(j - high_order))(), 1e-9);
        EXPECT_LE(xt::amax(xt::abs(h + j - fa - 0.625 * ref_k))(), 1e-10);
        const RealMatrix scaled = j;
        density = input;
        monopole.launch(lc);
        EXPECT_LE(xt::amax(xt::abs(0.625 * j - scaled))(), 1e-10);
    }
}

// PySCF 2.15.1 GHF.get_jk(hermi=0), spherical def2-SVP, direct_scf_tol=1e-13.
// O, H, H at x = 0, 1, 40 Å. D = vv^T couples two alpha s orbitals
// across the O d shell and one remote beta s orbital.
TEST(FockStage, LaunchMapsSphericalFarPairsAndPreservesSpinorExchange)
{
    using namespace cpu::scf;
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(200);
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = i == 2 ? 40.0 : i;
        frame.span(kAtom_y)[i] = 0;
        frame.span(kAtom_z)[i] = 0;
    }
    cpu::scf::internal::IntegralWorkspace ints(frame, BasisSet::Def2SVP);
    ASSERT_EQ(ints.n_basis, 24);
    ASSERT_EQ(ints.n_basis_cart, 25);
    RealMatrix density = xt::zeros<double>({48, 48});
    const int indices[] = {2, 14, 43};
    const double v[] = {0.5, 0.25, 0.625};
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
            density(indices[i], indices[j]) = v[i] * v[j];
    }
    const RealMatrix h = DensityBuilder::spinor_embed(ints.Hcore);
    cpu::Context rt;
    cpu::BuildContext bc{rt, frame};
    auto lc = at_stage(rt, frame, ATV::scf::Phase::fock);
    RealMatrix direct_j;
    RealMatrix direct_k;
    for (const auto& [route, order] :
         {std::pair{Coulomb::Direct, 10}, std::pair{Coulomb::CFMM, 10}, std::pair{Coulomb::CFMM, 0}})
    {
        RealMatrix fa;
        RealMatrix fb;
        RealMatrix j;
        double grid = 0;
        double ex = 0;
        double na = 0;
        double nb = 0;
        double solvent = 0;
        double pcm = 0;
        FockStage stage(true, true, cpu::xc::XCType::LSDA, GridLevel::SG0, 0, 0, -1, nullptr, ints, density, density,
                        fa, fb, j, grid, ex, na, nb, RI::None, AuxBasis::Def2JKFIT, true, nullptr, solvent, pcm, route,
                        order, 1e-9, nullptr, 0.0);
        stage.build(bc);
        stage.launch(lc);
        const RealMatrix k = h + j - fa;
        if (route == Coulomb::Direct)
        {
            direct_j = j;
            direct_k = k;
            EXPECT_NEAR(j(19, 19), 0.3562363987620802, 1e-8);
            EXPECT_NEAR(j(2, 14), 0.1312903383079012, 1e-8);
            EXPECT_NEAR(k(2, 14), 0.16681114273551167, 1e-10);
            EXPECT_NEAR(k(43, 43), 0.35044584267535583, 1e-10);
            EXPECT_NEAR(k(43, 2), 0.00515617078303685, 1e-10);
            EXPECT_NEAR(k(2, 43), 0.00515617078303685, 1e-10);
            continue;
        }
        EXPECT_LE(xt::amax(xt::abs(k - direct_k))(), 1e-10);
        if (order == 0)
        {
            EXPECT_GT(std::abs(j(19, 19) - direct_j(19, 19)), 1e-9);
        }
        else
        {
            EXPECT_LE(xt::amax(xt::abs(j - direct_j))(), 1e-8);
        }
    }
}

TEST(FockStage, ConstructorRejectsBothGeneralizedDensityFittingRoutes)
{
    using namespace cpu::scf;
    auto frame = make_h2_frame();
    cpu::scf::internal::IntegralWorkspace ints(frame, BasisSet::STO3G);
    RealMatrix density;
    RealMatrix fa;
    RealMatrix fb;
    RealMatrix j;
    double grid = 0;
    double ex = 0;
    double na = 0;
    double nb = 0;
    double solvent = 0;
    double pcm = 0;
    for (auto ri : {RI::None, RI::J, RI::JK})
    {
        const auto route = ri == RI::None ? Coulomb::RI : Coulomb::Direct;
        EXPECT_THROW(
            (FockStage(true, true, cpu::xc::XCType::LSDA, GridLevel::SG0, 0, 0, -1, nullptr, ints, density, density, fa,
                       fb, j, grid, ex, na, nb, ri, AuxBasis::Def2JKFIT, true, nullptr, solvent, pcm, route)),
            std::runtime_error);
    }
}

#endif // ATV_HAS_HF
