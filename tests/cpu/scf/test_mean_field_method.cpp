/// @file tests/cpu/scf/test_mean_field_method.cpp
/// @brief Unit tests of `cpu::scf::MeanFieldMethod` (cpu/scf/mean_field_method.h),
///        exercised through its concrete RHF / UHF / RKS methods: the outer
///        budget, the XC-provider admission of the Kohn-Sham constructors,
///        the QM/MM embedding surface (`as_embedding`, `qm_evaluator_name`,
///        embedding sites, the CPMD / XL-BOMD refusal of `evaluate`), the
///        guards `calc_energy()` / the nested entry raise before any SCF iteration
///        (occupation consistency, the per-element ECP <-> x2c
///        double-counting gate, Car-Parrinello refusing reversible trials,
///        SOSCF refused for Kohn-Sham), the Hcore initial guess of a
///        spin-polarized UHF (one iteration), and, when Evaluate is built,
///        the electronic-energy share and run-unit handling of one
///        in-plan RHF/STO-3G H2 evaluation.

#ifdef ATV_HAS_HF

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/electronic/aimd_method.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/internal/density_builder.h"
#include "atomiverse/cpu/scf/internal/eigen_solver.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/scf/scf_guess.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/electronic/xc_functional.h"

#ifdef ATV_HAS_EVALUATE
#include "atomiverse/cpu/evaluate/evaluate.h"
#endif

#include "support/wrapped_molecule.h"

using namespace ATV;
using namespace ATV::cpu::scf;

namespace
{

/// @brief Water (10 electrons), Å.
cpu::Frame make_water()
{
    cpu::Frame f(3);
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_x)[1] = 0.7572;
    f.span(kAtom_x)[2] = -0.7572;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_y)[2] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_z)[1] = -0.5860;
    f.span(kAtom_z)[2] = -0.5860;
    f.span(kAtom_atomic_number)[0] = 8;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_atomic_number)[2] = 1;
    f.span(kAtom_mass)[0] = 15.999;
    f.span(kAtom_mass)[1] = 1.008;
    f.span(kAtom_mass)[2] = 1.008;
    f.box = cpu::Box::cubic(50.0);
    return f;
}

/// @brief H2O frame (experimental-ish geometry, Å).
cpu::Frame make_h2o()
{
    cpu::Frame frame(3);
    frame.span(kAtom_atomic_number)[0] = 8;
    frame.span(kAtom_x)[0] = 0.0;
    frame.span(kAtom_y)[0] = 0.0;
    frame.span(kAtom_z)[0] = 0.1173;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_x)[1] = 0.0;
    frame.span(kAtom_y)[1] = 0.7572;
    frame.span(kAtom_z)[1] = -0.4692;
    frame.span(kAtom_atomic_number)[2] = 1;
    frame.span(kAtom_x)[2] = 0.0;
    frame.span(kAtom_y)[2] = -0.7572;
    frame.span(kAtom_z)[2] = -0.4692;
    frame.box = cpu::Box::cubic(100.0);
    return frame;
}

/// @brief H2 along z (Z = 1, box 20 Å).
/// @param bond H–H separation [Å].
cpu::Frame make_h2_frame(double bond = 0.74)
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_x)[1] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_z)[1] = bond;
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_mass)[0] = 1.008;
    f.span(kAtom_mass)[1] = 1.008;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(20.0);
    return f;
}

/// @brief I2 at 2.666 Å (iodine carries a def2-ECP).
cpu::Frame i2_frame()
{
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = 53;
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_atomic_number)[1] = 53;
    f.span(kAtom_x)[1] = 0.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = 2.666;
    f.box = cpu::Box::cubic(20.0);
    return f;
}

/// @brief XC provider that needs the density Laplacian, which the
///        molecular grids cannot supply (τ is now supplied for meta-GGAs).
class LaplacianFunctional final : public ATV::electronic::XcFunctional
{
  public:
    [[nodiscard]] ATV::electronic::XcIngredients ingredients() const noexcept override
    {
        return ATV::electronic::XcIngredients::Rho | ATV::electronic::XcIngredients::Laplacian;
    }
    [[nodiscard]] bool supports(ATV::electronic::XcSpin /*spin*/,
                                ATV::electronic::XcOrder /*order*/) const noexcept override
    {
        return true;
    }

  protected:
    void evaluate_batch(const ATV::electronic::XcBatch& /*in*/, ATV::electronic::XcOrder /*order*/,
                        ATV::electronic::XcOutput& /*out*/) const override
    {
    }
};

#ifdef ATV_HAS_EVALUATE
constexpr double kH2Bond = 0.7122; ///< H–H separation [Å]

/// @brief Energy the classical stub contributes, per launch [eV].
constexpr double kStubEnergy = 1.5;

/// @brief Classical `+=` energy source, the co-author of the QM term.
class AccumulatingStub final : public cpu::Potential
{
  public:
    /// @param e Energy added to `kEnergy` on every launch [eV].
    explicit AccumulatingStub(double e) : e_(e) {}
    [[nodiscard]] std::string name() const override { return "accumulating_stub"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        ++launches_;
        ctx.frame.meta.get(kEnergy) += e_;
    }
    /// Guards against a dead binding.
    [[nodiscard]] int launches() const { return launches_; }

  private:
    int launches_ = 0;
    double e_; ///< Contribution per launch [eV].
};
#endif // ATV_HAS_EVALUATE

} // namespace

TEST(MeanFieldMethod, SetMomAcceptsEmptyBetaChannel)
{
    UHF method{BasisSet::STO3G, 1, 0};
    const RealMatrix C = {{1., 0.}, {0., 1.}};
    const RealVector eps = {-0.5, 0.5};
    const SlaterDeterminant det(C, eps, RealVector{0., 1.}, 1, C, eps, RealVector{0., 0.}, 0);
    EXPECT_NO_THROW(method.set_mom(MomStyle::MOM, det));
    EXPECT_EQ(method.mom(), MomStyle::MOM);
}

TEST(MeanFieldMethod, SettersRejectValuesOutOfRange)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    RHF rhf{BasisSet::STO3G};
    EXPECT_THROW(rhf.set_convergence(0), std::invalid_argument);
    EXPECT_THROW(rhf.set_convergence(nan), std::invalid_argument);
    EXPECT_THROW(rhf.set_convergence(1e-9, 0.0), std::invalid_argument);
    EXPECT_THROW(rhf.set_convergence(1e-9, {}, -1.0), std::invalid_argument);
    EXPECT_THROW(rhf.set_max_iter(0), std::invalid_argument);
    EXPECT_THROW(rhf.set_diis(-1), std::invalid_argument);
    EXPECT_THROW(rhf.set_damping(1.5), std::invalid_argument);
    EXPECT_THROW(rhf.set_damping(nan), std::invalid_argument);
    EXPECT_THROW(rhf.set_grid(75, 0), std::invalid_argument);
    EXPECT_THROW(rhf.set_ghost_atoms({-1}), std::invalid_argument);
    EXPECT_THROW(rhf.set_point_charges({{0.0, 0.0, nan, 0.5}}), std::invalid_argument);
    // A refused call leaves the settings as they were.
    EXPECT_EQ(rhf.max_iter(), RHF{BasisSet::STO3G}.max_iter());
    EXPECT_TRUE(rhf.point_charges().empty());
}

TEST(MeanFieldMethod, ResidualToleranceFollowsEnergyTolerance)
{
    RHF rhf{BasisSet::STO3G};
    rhf.set_convergence(1e-10);
    EXPECT_DOUBLE_EQ(rhf.residual_tol(), 1e-5);
    rhf.set_convergence(1e-10, 1e-7);
    EXPECT_DOUBLE_EQ(rhf.residual_tol(), 1e-7);
}

// A method that has already solved uses the new grid like a fresh one.
TEST(MeanFieldMethod, SetGridAfterSolveChangesNextSolve)
{
    const auto frame = make_h2_frame();
    RKS reused{BasisSet::STO3G, cpu::xc::XCType::LSDA};
    reused.set_convergence(1e-12);
    reused.calc_energy(frame);
    const double fine = reused.energy();
    reused.set_grid(20, 50);
    reused.calc_energy(frame);
    RKS fresh{BasisSet::STO3G, cpu::xc::XCType::LSDA};
    fresh.set_convergence(1e-12);
    fresh.set_grid(20, 50);
    fresh.calc_energy(frame);
    EXPECT_NEAR(reused.energy(), fresh.energy(), 1e-11);
    EXPECT_GT(std::abs(fine - fresh.energy()), 1e-9);
}

TEST(MeanFieldMethod, DefaultBudgetIsIterationCap)
{
    // HF is a pure tag; a mean-field method is a nestable Driver, not a
    // Component.
    static_assert(!std::is_base_of_v<cpu::Component, cpu::HF>);
    static_assert(std::is_base_of_v<cpu::DriverNode, RHF>);
    static_assert(std::is_base_of_v<cpu::HF, RHF>);
    static_assert(!std::is_base_of_v<cpu::Component, RHF>);
    RHF rhf{BasisSet::STO3G};
    EXPECT_EQ(rhf.default_budget(), rhf.max_iter());
}

// A Kohn-Sham constructor admits only rho/sigma providers with energy and
// first derivatives: a Laplacian-dependent provider and a null provider are refused
// (exercised through the RKS constructor).
TEST(MeanFieldMethod, SelectFunctionalRejectsLaplacianOrNullProvider)
{
    EXPECT_THROW((RKS(BasisSet::STO3G, std::make_shared<LaplacianFunctional>())), std::invalid_argument);
    EXPECT_THROW((RKS(BasisSet::STO3G, std::shared_ptr<const ATV::electronic::XcFunctional>{})), std::invalid_argument);
}

// ── QM/MM embedding surface ─────────────────────────────────────────

TEST(MeanFieldMethod, AsEmbeddingExposesEmbeddingEvaluator)
{
    RHF rhf{BasisSet::STO3G};
    UHF uhf{BasisSet::STO3G, 0, 0};
    RKS rks{BasisSet::STO3G, cpu::xc::XCType::PBE};
    cpu::QmEvaluator* evaluators[] = {&rhf, &uhf, &rks};
    for (cpu::QmEvaluator* e : evaluators)
        EXPECT_NE(e->as_embedding(), nullptr);
}

TEST(MeanFieldMethod, QmEvaluatorNameIsNotEmpty)
{
    RHF rhf{BasisSet::STO3G};
    UHF uhf{BasisSet::STO3G, 0, 0};
    RKS rks{BasisSet::STO3G, cpu::xc::XCType::PBE};
    cpu::QmEvaluator* evaluators[] = {&rhf, &uhf, &rks};
    for (cpu::QmEvaluator* e : evaluators)
        EXPECT_FALSE(e->qm_evaluator_name().empty());
}

TEST(MeanFieldMethod, EmbeddingSitesReservesAndStoresPointCharges)
{
    RHF rhf{BasisSet::STO3G};
    cpu::EmbeddingEvaluator* emb = rhf.as_embedding();
    ASSERT_NE(emb, nullptr);
    EXPECT_GE(emb->embedding_sites(1).capacity(), 1u);
    emb->embedding_sites(0) = {{0.0, 0.0, 3.0, 0.5}};
    EXPECT_EQ(rhf.point_charges().size(), 1u);
}

TEST(MeanFieldMethod, SetSiteSelfEnergyStoresFlag)
{
    RHF rhf{BasisSet::STO3G};
    cpu::EmbeddingEvaluator* emb = rhf.as_embedding();
    ASSERT_NE(emb, nullptr);
    emb->set_site_self_energy(false);
    EXPECT_FALSE(rhf.embed_self_energy());
}

// Called as a QmEvaluator under a CPMD or XL-BOMD wrapper, `evaluate()` throws
// before solving.
TEST(MeanFieldMethod, EvaluateRejectsCpmdAndXlBomdPropagation)
{
    cpu::Frame frame(0);
    cpu::Context context;
    cpu::LaunchContext launch{context, frame, 0, 0};
    auto expect_refused = [&](RHF& method) {
        try
        {
            method.evaluate(launch);
            FAIL() << "expected std::runtime_error";
        }
        catch (const std::runtime_error& error)
        {
            EXPECT_NE(std::string(error.what()).find("QM/MM does not support CPMD or XL-BOMD"), std::string::npos)
                << error.what();
        }
    };
    cpu::electronic::CarParrinelloMethod<RHF> cp{RHF{BasisSet::STO3G}, 400.0};
    expect_refused(cp.method());
    cpu::electronic::XlBomdMethod<RHF> xl{RHF{BasisSet::STO3G}, 5};
    expect_refused(xl.method());
}

// Car-Parrinello propagation cannot score a reversible trial: the nested
// entry refuses it before the cold seed (no SCF work) and leaves the trial
// flag of the caller's context untouched.
TEST(MeanFieldMethod, RunNestedRejectsTrialEvaluationUnderCarParrinello)
{
    cpu::electronic::CarParrinelloMethod<RHF> rhf(RHF{BasisSet::STO3G}, 400.0);
    cpu::Frame frame(0);
    cpu::Context ctx;
    ctx.exec.trial_evaluation = true;
    EXPECT_THROW(rhf.run_nested_erased(ctx, frame, 1), std::runtime_error);
    EXPECT_TRUE(ctx.exec.trial_evaluation);
}

TEST(MeanFieldMethod, RunRejectsOddElectronCountForRestrictedMethod)
{
    auto frame = make_water();
    RHF rhf{BasisSet::STO3G, /*charge=*/1}; // 9 electrons
    EXPECT_THROW(rhf.calc_energy(frame), std::invalid_argument);
}

TEST(MeanFieldMethod, RunRejectsOccupationNotSummingToElectronCount)
{
    auto frame = make_water();      // 10 e-
    UHF uhf{BasisSet::STO3G, 5, 4}; // sum 9
    EXPECT_THROW(uhf.calc_energy(frame), std::invalid_argument);
}

TEST(MeanFieldMethod, RunRejectsX2cWithEcpElementNamingTheElement)
{
    // I2 + x2c + def2-ECP: throws before any SCF work, naming the element.
    auto frame = i2_frame();
    RHF rhf{BasisSet::Def2SVP};
    rhf.set_ecp("def2-ECP");
    rhf.set_x2c(true);
    try
    {
        rhf.calc_energy(frame);
        FAIL() << "expected std::runtime_error";
    }
    catch (const std::runtime_error& e)
    {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("I (Z=53)"), std::string::npos) << msg;
        EXPECT_NE(msg.find("x2c"), std::string::npos) << msg;
    }
}

TEST(MeanFieldMethod, SetVv10RequiresWb97mKohnSham)
{
    const auto wb97m = cpu::xc::XCType::WB97M;
    RKS rks{BasisSet::STO3G, wb97m};
    UKS uks{BasisSet::STO3G, 1, 1, wb97m};
    EXPECT_FALSE(rks.vv10());
    EXPECT_NO_THROW(rks.set_vv10(true));
    EXPECT_NO_THROW(uks.set_vv10(true));
    EXPECT_TRUE(rks.vv10() && uks.vv10());
    RKS pbe{BasisSet::STO3G, cpu::xc::XCType::PBE};
    RHF rhf{BasisSet::STO3G};
    EXPECT_THROW(pbe.set_vv10(true), std::invalid_argument);
    EXPECT_THROW(rhf.set_vv10(true), std::invalid_argument);
    EXPECT_NO_THROW(pbe.set_vv10(false));
}

// Every request that has no VV10 term, or no derivative of it, throws before a solve.
TEST(MeanFieldMethod, CalcEnergyRefusesWhatVv10DoesNotSupport)
{
    auto frame = make_h2_frame();
    const auto refused = [&](auto method) {
        method.set_vv10(true);
        EXPECT_THROW(method.calc_forces(frame), std::invalid_argument);
        EXPECT_THROW(Hessian{method}.run(frame), std::invalid_argument);
        EXPECT_THROW((void)TDA{method}.solve(1), std::invalid_argument);
        EXPECT_THROW((void)TDDFT{method}.solve(1), std::invalid_argument);
        for (double fraction : {0.0, 0.1})
        {
            method.set_exact_exchange(fraction);
            EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
        }
        method.set_exact_exchange({});
        method.set_dispersion(D4{});
        EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
        method.set_dispersion({});
        method.set_soscf(true);
        EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
        method.set_soscf(false);
        WithSolvent solvated{std::move(method), SolventModel::CPCM, 78.4};
        EXPECT_THROW(solvated.calc_energy(frame), std::invalid_argument);
    };
    refused(RKS{BasisSet::STO3G, cpu::xc::XCType::WB97M});
    refused(UKS{BasisSet::STO3G, 1, 1, cpu::xc::XCType::WB97M});
    UKS uks{BasisSet::STO3G, 1, 1, cpu::xc::XCType::WB97M};
    uks.set_vv10(true);
    EXPECT_THROW(uks.delta_scf(frame, 0, 1), std::invalid_argument);
}

TEST(MeanFieldMethod, RunRejectsSoscfForKohnSham)
{
    cpu::Frame f = make_h2_frame();
    RKS rks{BasisSet::STO3G, cpu::xc::XCType::PBE};
    rks.set_soscf(true); // HF-only in this link — no fallback
    EXPECT_THROW(rks.calc_energy(f), std::invalid_argument);
}

TEST(MeanFieldMethod, CalcForcesOfAWrappedMoleculeEqualTheWholeOnes)
{
    // A fresh method each time: a warm start would stop at another point within the SCF tolerance.
    const auto check = [](auto make) {
        const auto evaluate = [&](cpu::Frame& f) {
            auto method = make();
            method.set_convergence(1e-10);
            method.calc_forces(f);
        };
        atv_test::expect_wrap_changes_nothing(make_water(), evaluate, 1e-8);
    };
    check([] { return RHF{BasisSet::STO3G}; });
    check([] { return UHF{BasisSet::STO3G, 5, 4, 1}; });
    check([] { return RKS{BasisSet::STO3G, cpu::xc::XCType::PBE}; });
}

// One iteration from the automatic Hcore guess of an open-shell UHF equals
// one iteration from the explicit Aufbau density of the Hcore orbitals.
TEST(MeanFieldMethod, RunHcoreGuessOfSpinPolarizedUhfMatchesExplicitAufbau)
{
    auto frame = make_h2o();
    constexpr auto basis = BasisSet::STO3G;
    constexpr int charge = 1;
    constexpr int n_alpha = 5;
    constexpr int n_beta = 4;
    // The explicit AO density must use the same unit-norm contractions as UHF.
    const internal::IntegralWorkspace ints{frame, basis, charge, false, {}, {}, false, /*normalize_sto3g=*/true};
    const auto orbitals = internal::EigenSolver{}.step(ints.Hcore, ints.S);
    const internal::DensityBuilder density;
    SCFInitialGuess guess;
    guess.P_alpha = density.step(orbitals.second, n_alpha, ints.n_basis);
    guess.P_beta = density.step(orbitals.second, n_beta, ints.n_basis);
    guess.has_alpha = guess.has_beta = true;

    UHF explicit_aufbau{basis, n_alpha, n_beta, charge};
    UHF automatic{basis, n_alpha, n_beta, charge};
    for (auto* method : {&explicit_aufbau, &automatic})
    {
        method->set_max_iter(1);
        method->set_init_guess(InitGuess::Hcore);
        method->set_threads(1);
    }
    explicit_aufbau.calc_energy(frame, &guess);
    automatic.calc_energy(frame);

    EXPECT_NEAR(automatic.energy(), explicit_aufbau.energy(), 1e-11);
    for (auto spin : {SlaterDeterminant::Spin::alpha, SlaterDeterminant::Spin::beta})
    {
        EXPECT_LT(
            xt::amax(xt::abs(automatic.determinant().density(spin) - explicit_aufbau.determinant().density(spin)))(),
            1e-11);
    }
}

TEST(MeanFieldMethod, RunFallsBackToHcoreWhenMinaoLacksArgon)
{
    cpu::Frame frame(1);
    frame.span(ATV::kAtom_atomic_number)[0] = 18;
    UHF hcore{BasisSet::Pople631G, 9, 9};
    UHF fallback{BasisSet::Pople631G, 9, 9};
    fallback.set_init_guess(InitGuess::MINAO);
    ::testing::internal::CaptureStdout();
    for (auto* method : {&hcore, &fallback})
    {
        method->set_max_iter(1);
        method->set_threads(1);
        method->calc_energy(frame);
    }
    EXPECT_NE(::testing::internal::GetCapturedStdout().find("MINAO unavailable for Z=18, using Hcore"),
              std::string::npos);
    EXPECT_NEAR(fallback.energy(), hcore.energy(), 1e-11);
}

namespace
{

/// @brief Visit one instance of every mean-field method on neutral water.
template <typename Visit>
void for_each_method(Visit&& visit)
{
    constexpr auto basis = BasisSet::STO3G;
    using cpu::xc::XCType;
    visit(RHF{basis});
    visit(UHF{basis, 6, 4});
    visit(ROHF{basis, 6, 4});
    visit(GHF{basis, 10});
    visit(RKS{basis, XCType::LSDA});
    visit(UKS{basis, 6, 4, XCType::LSDA});
    visit(ROKS{basis, 6, 4, XCType::LSDA});
}

} // namespace

// A standalone energy may stop early: the caller reads converged().
TEST(MeanFieldMethod, RunReturnsUnconvergedEnergy)
{
    for_each_method([](auto method) {
        SCOPED_TRACE(method.name());
        auto frame = make_h2o();
        method.set_max_iter(2);
        EXPECT_NO_THROW(method.calc_energy(frame));
        EXPECT_FALSE(method.converged());
        EXPECT_EQ(method.iterations(), 2);
    });
}

TEST(MeanFieldMethod, ForcesRejectsUnconvergedScf)
{
    for_each_method([](auto method) {
        SCOPED_TRACE(method.name());
        auto frame = make_h2o();
        frame.span(kAtom_fx)[0] = 7.0;
        method.set_max_iter(2);
        EXPECT_THROW(method.calc_forces(frame), std::runtime_error);
        EXPECT_EQ(frame.span(kAtom_fx)[0], 7.0);
    });
}

#ifdef ATV_HAS_EVALUATE
// A parent loop never reads converged(), so a mounted method must throw even
// when only the energy is wanted.
TEST(MeanFieldMethod, RunNestedRejectsUnconvergedScf)
{
    for_each_method([](auto method) {
        SCOPED_TRACE(method.name());
        for (const bool gradient : {false, true})
        {
            auto frame = make_h2o();
            method.set_max_iter(2);
            method.set_compute_force(gradient);
            cpu::Evaluate eval;
            eval.set_units("metal");
            eval.on(evaluate::Phase::evaluate).add_ref(method);
            eval.build();
            EXPECT_THROW(eval.run(frame), std::runtime_error);
        }
    });
}

// A budget below the method's own cap asks for the truncated energy.
TEST(MeanFieldMethod, RunNestedAcceptsSmallerBudget)
{
    auto frame = make_h2o();
    RHF rhf{BasisSet::STO3G};
    rhf.set_compute_force(false);
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.on(evaluate::Phase::evaluate).add_ref(rhf, /*order=*/0, /*budget=*/2);
    eval.build();
    EXPECT_NO_THROW(eval.run(frame));
    EXPECT_FALSE(rhf.converged());
    EXPECT_EQ(rhf.iterations(), 2);
}

// After a pass co-bound with a classical source, `kEnergy` carries the sum
// but `kEnergyElectronic` carries the QM share alone. The classical stub
// deliberately does not touch `kEnergyElectronic`: the electronic term is a
// measurement, not a copy of `kEnergy`.
TEST(MeanFieldMethod, EvaluateWritesOnlyItsOwnShareToElectronicEnergy)
{
    cpu::Frame frame = make_h2_frame(kH2Bond);

    AccumulatingStub stub{kStubEnergy};
    RHF rhf{BasisSet::STO3G};
    rhf.set_compute_force(false);

    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.on(evaluate::Phase::evaluate).add_ref(stub, /*order=*/0);
    eval.on(evaluate::Phase::evaluate).add_ref(rhf, /*order=*/10);
    eval.set_threads(1);
    eval.build();
    eval.run(frame);

    ASSERT_EQ(stub.launches(), 1);

    const double electronic = rhf.energy() * units::kHartreeInEv;
    EXPECT_NEAR(frame.meta.get(kEnergy), kStubEnergy + electronic, 1e-10);
    EXPECT_NEAR(frame.meta.get(kEnergyElectronic), electronic, 1e-10);
}

// An RHF/STO-3G H2 evaluation in each run unit style gives the energy and
// forces of the native electronic run, written into the frame's own force
// buffer.
TEST(MeanFieldMethod, SetUnitsGivesSameEnergyAndForcesInEveryRunStyle)
{
    cpu::Frame native(2);
    units::annotate(native, "electronic");
    native.span(kAtom_x)[1] = .8;
    for (int i = 0; i < 2; ++i)
    {
        native.span(kAtom_atomic_number)[i] = 1;
        native.span(kAtom_mass)[i] = 1.008;
    }
    native.box = cpu::Box::cubic(20.);
    RHF reference{BasisSet::STO3G};
    reference.calc_forces(native);
    for (const auto* style : {"metal", "real", "si", "electron", "micro", "nano", "cgs"})
    {
        SCOPED_TRACE(style);
        auto work = units::convert(native, style);
        auto* const force = work.span(kAtom_fx).data();
        cpu::Evaluate evaluation;
        evaluation.set_units(style);
        RHF method{BasisSet::STO3G};
        method.set_units(style);
        evaluation.on(evaluate::Phase::evaluate).add(std::move(method));
        evaluation.build();
        evaluation.run(work);
        EXPECT_EQ(force, work.span(kAtom_fx).data());
        auto result = units::convert(work, "electronic");
        EXPECT_NEAR(result.meta.get(kEnergy), native.meta.get(kEnergy), 1.e-9);
        for (int i = 0; i < 2; ++i)
            EXPECT_NEAR(result.span(kAtom_fx)[i], native.span(kAtom_fx)[i], 1.e-8);
    }
}
#endif // ATV_HAS_EVALUATE

#endif // ATV_HAS_HF
