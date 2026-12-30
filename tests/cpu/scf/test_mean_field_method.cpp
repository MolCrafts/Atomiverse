/// @file tests/cpu/scf/test_mean_field_method.cpp
/// @brief Unit tests of `cpu::scf::MeanFieldMethod` (cpu/scf/mean_field_method.h),
///        exercised through its concrete methods: the outer budget, the
///        XC-provider admission of the Kohn-Sham constructors, the QM/MM
///        embedding surface, and the refusals of `calc_energy()` and
///        `calc_forces()`. The other parts are tested in the
///        test_mean_field_*.cpp file of each source file.

#ifdef ATV_HAS_HF

#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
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
#include "support/reference.h"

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

namespace
{
// PySCF 2.15.1, Libxc 7.2.2 (450,236), spherical def2-SVP, level 3
// (alignment 1, unsorted, small_rho_cutoff=0), MINAO, DIIS 8, no damping,
// conv_tol=1e-11, conv_tol_grad=1e-8. Each record pairs make_rdm1() with
// kernel() [Ha] and -nuc_grad_method().kernel() [Ha/Bohr], grid_response=True.
// Water and its cation: O at the origin, H (1.41,1.09,-.22), H (-1.28,1.13,.62)
// in Bohr. H at the origin. OH: O at the origin, H (0,0,1.83) Bohr.
// The grid resolves several stationary OH pi orientations. Besides MINAO,
// seed beta O 2p with 1e-5 |p><p| at 0, 22, 32 and 45 degrees from x in xy.
// Each density must reproduce its own energy and forces.
struct M062XPin
{
    std::string name;
    int charge{}, alpha{}, beta{};
    xt::xtensor<double, 2> atoms, forces;
    SCFInitialGuess density;
    double energy{};

    void read(atv_test::Reference& in)
    {
        in(name, charge, alpha, beta, atoms, density.P_alpha);
        density.has_alpha = true;
        density.has_beta = alpha != beta;
        if (density.has_beta)
            in(density.P_beta);
        in(energy, forces);
    }
};

template <class Check>
void for_each_m062x_state(Check check)
{
    const auto pins = atv_test::Reference::load<std::vector<M062XPin>>("m06_2x");
    ASSERT_EQ(pins.size(), 8u);
    for (const auto& pin : pins)
    {
        SCOPED_TRACE(pin.name);
        cpu::Frame frame(static_cast<LocalInt>(pin.atoms.shape()[0]));
        frame.box = cpu::Box::cubic(40);
        for (LocalInt i = 0; i < frame.nlocal(); ++i)
        {
            frame.span(kAtom_atomic_number)[i] = static_cast<int>(pin.atoms(i, 0));
            frame.span(kAtom_x)[i] = pin.atoms(i, 1) * units::kBohrInAngstrom;
            frame.span(kAtom_y)[i] = pin.atoms(i, 2) * units::kBohrInAngstrom;
            frame.span(kAtom_z)[i] = pin.atoms(i, 3) * units::kBohrInAngstrom;
        }
        const auto evaluate = [&](auto method) {
            method.set_grid(GridLevel::Fine);
            method.set_damping(0);
            method.set_diis(8);
            method.set_convergence(1e-11, 1e-8);
            check(method, frame, pin);
        };
        constexpr auto xc = cpu::xc::XCType::M062X;
        if (pin.density.has_beta)
            evaluate(UKS{BasisSet::Def2SVP, pin.alpha, pin.beta, xc, pin.charge});
        else
            evaluate(RKS{BasisSet::Def2SVP, xc});
    }
}
} // namespace

TEST(MeanFieldMethod, CalcEnergyAtM062XReferenceDensity)
{
    for_each_m062x_state([](auto& method, cpu::Frame& frame, const M062XPin& pin) {
        method.set_max_iter(1);
        const auto result = method.calc_energy(frame, &pin.density);
        EXPECT_NEAR(result.energy_ha, pin.energy, 1e-8);
    });
}

TEST(MeanFieldMethod, CalcForcesAtM062XReferenceDensity)
{
    for_each_m062x_state([](auto& method, cpu::Frame& frame, const M062XPin& pin) {
        // Two evaluations are needed to check the energy change at a fixed point.
        method.set_max_iter(2);
        const auto result = method.calc_forces(frame, &pin.density);
        ASSERT_TRUE(method.converged());
        EXPECT_NEAR(method.energy(), pin.energy, 1e-8);
        ASSERT_EQ(result.forces.shape(), pin.forces.shape());
        for (LocalInt i = 0; i < frame.nlocal(); ++i)
            for (int d = 0; d < 3; ++d)
                EXPECT_NEAR(result.forces(i, d) * units::kEvPerAngstromInHartreePerBohr, pin.forces(i, d), 1e-6)
                    << i << ',' << d;
    });
}

#endif // ATV_HAS_HF
