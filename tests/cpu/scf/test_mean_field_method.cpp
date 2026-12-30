/// @file tests/cpu/scf/test_mean_field_method.cpp
/// @brief Unit tests of `cpu::scf::MeanFieldMethod` (cpu/scf/mean_field_method.h),
///        exercised through its concrete methods: the outer budget, the
///        XC-provider admission of the Kohn-Sham constructors, the QM/MM
///        embedding surface, and the refusals of `calc_energy()` and
///        `calc_forces()`. The other parts are tested in the
///        test_mean_field_*.cpp file of each source file.

#ifdef ATV_HAS_HF

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/electronic/aimd_method.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/scf/scf_guess.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/electronic/xc_functional.h"

#include "cpu/scf/mean_field_helpers.h"
#include "cpu/scf/pins/m06_2x.h"

using namespace ATV;
using namespace ATV::cpu::scf;
using atv_test::scf::for_each_method;
using atv_test::scf::make_h2_frame;
using atv_test::scf::make_h2o;
using atv_test::scf::make_water;

namespace
{

/// @brief XC provider that needs the density Laplacian, which the
///        molecular grids cannot supply (τ is supplied for meta-GGAs).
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

} // namespace

TEST(MeanFieldMethod, DiisErrorRejectsMissingResult)
{
    const RHF rhf{BasisSet::STO3G};
    EXPECT_THROW(static_cast<void>(rhf.diis_error()), std::logic_error);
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

TEST(MeanFieldMethod, SetExactExchangeDistinguishesZeroFromDefault)
{
    RKS method{BasisSet::STO3G, cpu::xc::XCType::PBE0};
    EXPECT_FALSE(method.exact_exchange());
    method.set_exact_exchange(0.0);
    EXPECT_EQ(method.exact_exchange(), 0.0);
    method.set_exact_exchange(1.25);
    EXPECT_EQ(method.exact_exchange(), 1.25);
    method.set_exact_exchange(std::nullopt);
    EXPECT_FALSE(method.exact_exchange());
}

TEST(MeanFieldMethod, SetExactExchangeRejectsInvalidFractionsWithoutMutation)
{
    UKS method{BasisSet::STO3G, 5, 4, cpu::xc::XCType::PBE0};
    method.set_exact_exchange(0.4);
    for (double bad : {-0.1, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
    {
        EXPECT_THROW(method.set_exact_exchange(bad), std::invalid_argument);
        EXPECT_EQ(method.exact_exchange(), 0.4);
    }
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

TEST(MeanFieldMethod, SetDispersionCopiesReplacesAndClears)
{
    RKS method{BasisSet::STO3G, cpu::xc::XCType::PBE};
    D4 d4;
    method.set_dispersion(d4);
    d4.set_three_body(1);
    ASSERT_TRUE(method.dispersion());
    EXPECT_EQ(method.dispersion()->s9(), 0);
    method.set_dispersion(d4);
    ASSERT_TRUE(method.dispersion());
    EXPECT_EQ(method.dispersion()->s9(), 1);
    method.set_dispersion(std::nullopt);
    EXPECT_FALSE(method.dispersion());
}

TEST(MeanFieldMethod, SetDispersionRejectsChargeMismatchWithoutReplacement)
{
    UKS method{BasisSet::STO3G, 5, 4, cpu::xc::XCType::PBE, 1};
    D4 d4;
    d4.set_charge(1);
    method.set_dispersion(d4);
    d4.set_charge(0.5);
    EXPECT_THROW(method.set_dispersion(d4), std::invalid_argument);
    ASSERT_TRUE(method.dispersion());
    EXPECT_EQ(method.dispersion()->charge(), 1);
}

// A standalone energy may stop early: the caller reads converged().
TEST(MeanFieldMethod, RunReturnsUnconvergedEnergy)
{
    for_each_method([](auto method) {
        SCOPED_TRACE(method.name());
        auto frame = make_h2o();
        method.set_max_iter(2);
        const auto result = method.calc_energy(frame);
        EXPECT_FALSE(result.converged);
        EXPECT_FALSE(method.converged());
        EXPECT_EQ(result.iterations, 2);
        EXPECT_EQ(method.iterations(), 2);
        EXPECT_EQ(result.energy_ha, method.energy());
        EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), result.energy_ha * units::kHartreeInEv);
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

TEST(MeanFieldMethod, CalcEnergyAtM062XReferenceDensity)
{
    atv_test::scf::for_each_m062x_state([](cpu::Frame& frame, const auto& pin, const SlaterDeterminant& det) {
        SCFInitialGuess guess;
        guess.has_alpha = true;
        guess.has_beta = !det.restricted();
        if (det.restricted())
        {
            guess.P_alpha = det.density_total();
        }
        else
        {
            guess.P_alpha = det.density(SlaterDeterminant::Spin::alpha);
            guess.P_beta = det.density(SlaterDeterminant::Spin::beta);
        }
        const auto check = [&](auto method) {
            method.set_max_iter(1);
            method.set_grid(GridLevel::Fine);
            const auto result = method.calc_energy(frame, &guess);
            EXPECT_NEAR(result.energy_ha, pin.energy, 1e-8);
        };
        constexpr auto xc = cpu::xc::XCType::M062X;
        if (det.restricted())
        {
            check(RKS{BasisSet::Def2SVP, xc});
        }
        else
        {
            check(UKS{BasisSet::Def2SVP, pin.alpha, pin.beta, xc, pin.charge});
        }
    });
}

#endif // ATV_HAS_HF
