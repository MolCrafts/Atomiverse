/// @file tests/cpu/scf/test_post_hf.cpp
/// @brief Unit tests of the post-Hartree–Fock products of cpu/scf/post_hf.h:
///        `MP2`, `FCI`, `CASCI`, `CASSCF`, `CCSD` and `CC2`.
///
/// Driver shape and argument handling only: what the constructors store and
/// reject, the plan each
/// constructor builds, and the refusals that are raised before any solve.

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/electronic/aimd_method.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/ghf.h"
#include "atomiverse/cpu/scf/post_hf.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/rohf.h"
#include "atomiverse/cpu/scf/uhf.h"

#include "cpu/scf/driver_plan_helpers.h"

using namespace ATV;

namespace
{

using Casscf = cpu::scf::CASSCF<cpu::scf::RHF>;
using Ccsd = cpu::scf::CCSD<cpu::scf::RHF>;
using Cc2 = cpu::scf::CC2<cpu::scf::RHF>;

} // namespace

// ── MP2 ───────────────────────────────────────────────────────────────────

TEST(MP2, SetFrozenRejectsGeneralizedCore)
{
    cpu::scf::GHF ghf{cpu::scf::BasisSet::STO3G, 3};
    cpu::scf::MP2 mp(ghf);
    mp.set_frozen(0);
    EXPECT_THROW(mp.set_frozen(1), std::invalid_argument);
    EXPECT_EQ(mp.frozen(), 0);
}

TEST(MP2, SetSpinScalingRequiresUnitWeightsForGeneralizedSpinors)
{
    cpu::scf::GHF ghf{cpu::scf::BasisSet::STO3G, 3};
    cpu::scf::MP2 mp(ghf);
    mp.set_spin_scaling(1., 1.);
    EXPECT_THROW(mp.set_spin_scaling(0., 1.), std::invalid_argument);
    EXPECT_THROW(mp.set_spin_scaling(1., 0.), std::invalid_argument);
    EXPECT_DOUBLE_EQ(mp.os_scale(), 1.);
    EXPECT_DOUBLE_EQ(mp.ss_scale(), 1.);
}

TEST(MP2, CalcForcesRejectsGeneralizedReferenceBeforeSolving)
{
    cpu::scf::GHF ghf{cpu::scf::BasisSet::STO3G, 3};
    cpu::Frame frame;
    cpu::scf::MP2 mp(ghf);
    EXPECT_THROW(mp.calc_forces(frame), std::invalid_argument);
}

TEST(MP2, CalcDensityRefusesPeriodicReferencesBeforeSolving)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    rhf.set_periodic(true);
    cpu::Frame frame;
    cpu::scf::MP2 mp2(rhf);
    EXPECT_THROW(mp2.calc_density(frame), std::invalid_argument);
}

TEST(MP2, CalcForcesRefusesUnsupportedRomp2BeforeSolving)
{
    cpu::scf::ROHF ref{cpu::scf::BasisSet::STO3G, 5, 4};
    cpu::Frame frame;
    cpu::scf::MP2 mp2(ref);
    const auto expect_refused = [&](const char* reason) {
        try
        {
            mp2.calc_forces(frame);
            FAIL() << "Expected ROMP2 forces to reject " << reason;
        }
        catch (const std::invalid_argument& error)
        {
            EXPECT_NE(std::string(error.what()).find(reason), std::string::npos) << error.what();
        }
    };

    mp2.set_semicanonical(true);
    expect_refused("set_semicanonical(false)");
    mp2.set_semicanonical(false);
    mp2.set_frozen(1);
    expect_refused("frozen-core MP2 gradients");
    mp2.set_frozen(0);
    mp2.set_spin_scaling(1.2, 1.0 / 3);
    expect_refused("spin-component-scaled MP2 gradients");
    mp2.set_spin_scaling(1, 1);
    ref.set_density_fitting(cpu::scf::RI::JK);
    expect_refused("RI-MP2 gradients");
    ref.set_density_fitting(cpu::scf::RI::None);
    ref.set_predictor();
    expect_refused("density predictor");
}

TEST(MP2, RunPropagatesRefusalOfReferenceRun)
{
    // Public wrapper configures CP; standalone reference run refuses it before
    // any integral/SCF work. MP2 still receives the supported concrete RHF type.
    cpu::electronic::CarParrinelloMethod<cpu::scf::RHF> cp(cpu::scf::RHF{cpu::scf::BasisSet::STO3G}, 400.0);
    auto& method = cp.method();
    cpu::scf::MP2<cpu::scf::RHF> mp2(method);
    cpu::Frame frame;
    EXPECT_THROW(mp2.calc_energy(frame), std::logic_error);
}

TEST(FCI, SetNStatesValidatesBeforeChangingCount)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    cpu::scf::FCI ci{rhf};
    EXPECT_EQ(ci.n_states(), 1);
    ci.set_n_states(3);
    EXPECT_THROW(ci.set_n_states(0), std::invalid_argument);
    EXPECT_THROW(ci.set_n_states(2001), std::invalid_argument);
    EXPECT_EQ(ci.n_states(), 3);
}

TEST(CASCI, SetNStatesValidatesBeforeChangingCount)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    cpu::scf::CASCI ci{rhf};
    EXPECT_EQ(ci.n_states(), 1);
    ci.set_n_states(3);
    EXPECT_THROW(ci.set_n_states(0), std::invalid_argument);
    EXPECT_THROW(ci.set_n_states(2001), std::invalid_argument);
    EXPECT_EQ(ci.n_states(), 3);
}

// ── CASSCF ────────────────────────────────────────────────────────────────

TEST(CASSCF, ConstructorDerivesToleranceAndCapFromTheReference)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    rhf.set_convergence(1e-12);
    Casscf single{rhf, /*ncas=*/2, /*nelecas=*/4};
    EXPECT_EQ(single.ncas(), 2);
    EXPECT_EQ(single.nelecas(), 4);
    EXPECT_TRUE(single.weights().empty());
    EXPECT_DOUBLE_EQ(single.tol(), 1e-8);
    EXPECT_EQ(single.max_iter(), 50);
    rhf.set_convergence(1e-6);
    EXPECT_DOUBLE_EQ(single.tol(), 1e-6);
    // An average of roots needs the tight gradient and many more steps.
    const Casscf average{rhf, 2, 2, {0.5, 0.5}};
    EXPECT_EQ(average.weights(), (std::vector<double>{0.5, 0.5}));
    EXPECT_DOUBLE_EQ(average.tol(), 1e-8);
    EXPECT_EQ(average.max_iter(), 500);
}

TEST(CASSCF, SetConvergenceReplacesTheDerivedToleranceAndRejectsBadValues)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Casscf mc{rhf, 2, 2};
    mc.set_convergence(1e-6);
    EXPECT_DOUBLE_EQ(mc.tol(), 1e-6);
    for (double tol : {0., -1., static_cast<double>(NAN), static_cast<double>(INFINITY)})
        EXPECT_THROW(mc.set_convergence(tol), std::invalid_argument);
    EXPECT_DOUBLE_EQ(mc.tol(), 1e-6);
}

TEST(CASSCF, SetMaxIterReplacesTheDerivedCapAndRejectsZero)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Casscf mc{rhf, 2, 2};
    mc.set_max_iter(12);
    EXPECT_EQ(mc.max_iter(), 12);
    EXPECT_THROW(mc.set_max_iter(0), std::invalid_argument);
}

TEST(CASSCF, ConstructorRejectsEmptyActiveSpace)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    EXPECT_THROW(Casscf(rhf, /*ncas=*/0, /*nelecas=*/2), std::invalid_argument);
}

TEST(CASSCF, ConstructorChecksOpenShellSpinAndCapacity)
{
    using Open = cpu::scf::CASSCF<cpu::scf::ROHF>;
    cpu::scf::ROHF ref{cpu::scf::BasisSet::STO3G, 5, 3};
    EXPECT_NO_THROW(Open(ref, 2, 2)); // no active beta electrons
    EXPECT_THROW(Open(ref, 2, -2), std::invalid_argument);
    EXPECT_THROW(Open(ref, 2, 0), std::invalid_argument);
    EXPECT_THROW(Open(ref, 3, 3), std::invalid_argument);
    EXPECT_THROW(Open(ref, 2, 4), std::invalid_argument);
    EXPECT_THROW(Open(ref, 6, 10), std::invalid_argument);
    EXPECT_THROW(Open(ref, 15, 2), std::invalid_argument);
    EXPECT_THROW(Open(ref, 9, 8), std::invalid_argument); // C(9,5) C(9,3) > 2000
    EXPECT_THROW(Open(ref, 3, 2, {1.}), std::invalid_argument);
}

TEST(CASSCF, CalcForcesRejectsOpenShellBeforeScf)
{
    cpu::scf::ROHF ref{cpu::scf::BasisSet::STO3G, 2, 1};
    cpu::scf::CASSCF method{ref, 2, 1};
    cpu::Frame frame;
    EXPECT_THROW(method.calc_forces(frame), std::invalid_argument);
    EXPECT_FALSE(ref.has_result());
}

TEST(NEVPT2, CalcEnergyRejectsOpenShellBeforeScf)
{
    cpu::scf::ROHF ref{cpu::scf::BasisSet::STO3G, 2, 1};
    cpu::scf::NEVPT2 method{ref};
    cpu::Frame frame;
    try
    {
        method.calc_energy(frame, 2, 1);
        FAIL() << "NEVPT2 must reject an open-shell reference before SCF";
    }
    catch (const std::invalid_argument& e)
    {
        EXPECT_NE(std::string(e.what()).find("closed-shell RHF"), std::string::npos);
    }
    EXPECT_FALSE(ref.has_result());
}

TEST(CASSCF, ConstructorChecksEnsembleWeights)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    for (const auto& w : std::vector<std::vector<double>>{{}, {1.1, -0.1}, {0.5}, {NAN}, {INFINITY}})
        EXPECT_THROW(Casscf(rhf, 2, 2, w), std::invalid_argument);
    EXPECT_NO_THROW(Casscf(rhf, 2, 2, {1., 0.}));
    EXPECT_NO_THROW(Casscf(rhf, 2, 2, {1.}));
}

TEST(CASSCF, DefaultBudgetIsMacroCap)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Casscf mc{rhf, /*ncas=*/2, /*nelecas=*/4};
    EXPECT_EQ(mc.default_budget(), mc.max_iter());
}

TEST(CASSCF, ConvergedIsFalseBeforeRun)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Casscf mc{rhf, /*ncas=*/2, /*nelecas=*/4};
    EXPECT_FALSE(mc.converged());
}

TEST(CASSCF, PlanHoldsOneStagePerMcPhaseAndOrbitalCriterion)
{
    static_assert(std::is_base_of_v<cpu::Driver<ATV::mc::Phase>, Casscf>,
                  "cpu::scf::CASSCF must be cpu::Driver<mc::Phase>");
    static_assert(std::is_base_of_v<cpu::DriverNode, Casscf>, "cpu::scf::CASSCF must be a nestable DriverNode");
    static_assert(!std::is_base_of_v<cpu::HF, Casscf>, "cpu::scf::CASSCF must not carry the HF tag");
    static_assert(!std::is_base_of_v<cpu::Component, Casscf>, "cpu::scf::CASSCF must not be a Component");

    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Casscf mc{rhf, /*ncas=*/2, /*nelecas=*/4};
    atv_test::scf::expect_plan_has_one_stage_per_phase(
        mc,
        std::array<ATV::mc::Phase, 4>{ATV::mc::Phase::rotate, ATV::mc::Phase::casci, ATV::mc::Phase::gradient,
                                      ATV::mc::Phase::check},
        std::array<const char*, 4>{"casscf_rotate", "casscf_casci", "casscf_gradient", "casscf_check"},
        "casscf_orbital");
}

// ── CCSD ──────────────────────────────────────────────────────────────────

TEST(CCSD, SetFrozenRejectsNegativeCounts)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf};
    EXPECT_EQ(ccsd.frozen(), 0);
    ccsd.set_frozen(1);
    EXPECT_EQ(ccsd.frozen(), 1);
    EXPECT_THROW(ccsd.set_frozen(-1), std::invalid_argument);
}

TEST(CCSD, SetPnoThresholdRestrictsTheEvaluatorToEnergy)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd cc{rhf};
    EXPECT_FALSE(cc.pno_threshold());
    EXPECT_THROW(cc.set_pno_threshold(-1.), std::invalid_argument);
    cc.set_pno_threshold(0.);
    EXPECT_FALSE(cc.provides_force());
    cpu::Frame frame(2);
    EXPECT_THROW(cc.calc_forces(frame), std::invalid_argument);
    EXPECT_THROW(cc.eom_ee_ccsd(frame), std::invalid_argument);
    cc.set_pno_threshold(std::nullopt);
    EXPECT_TRUE(cc.provides_force());
}

TEST(CCSD, DefaultBudgetIsIterationCap)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf};
    ccsd.set_max_iter(40);
    EXPECT_EQ(ccsd.default_budget(), 40);
}

TEST(CCSD, ConvergedIsFalseBeforeRun)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf};
    EXPECT_FALSE(ccsd.converged());
}

TEST(CCSD, PlanHoldsOneStagePerCcPhaseAndAmplitudeCriterion)
{
    static_assert(std::is_base_of_v<cpu::Driver<ATV::cc::Phase>, Ccsd>,
                  "cpu::scf::CCSD must be cpu::Driver<cc::Phase>");
    static_assert(std::is_base_of_v<cpu::DriverNode, Ccsd>, "cpu::scf::CCSD must be a nestable DriverNode");
    static_assert(!std::is_base_of_v<cpu::HF, Ccsd>, "cpu::scf::CCSD must not carry the HF tag");
    static_assert(!std::is_base_of_v<cpu::Component, Ccsd>, "cpu::scf::CCSD must not be a Component");

    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf};
    atv_test::scf::expect_plan_has_one_stage_per_phase(
        ccsd,
        std::array<ATV::cc::Phase, 4>{ATV::cc::Phase::update, ATV::cc::Phase::mix, ATV::cc::Phase::energy,
                                      ATV::cc::Phase::check},
        std::array<const char*, 4>{"ccsd_update", "ccsd_mix", "ccsd_energy", "ccsd_check"}, "ccsd_amplitude");
}

TEST(AmplitudeConverged, VerdictRequiresResidualStrictlyBelowTolerance)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf};
    ccsd.set_convergence(1e-8);
    const auto& criteria = ccsd.plan().lifecycle_only;
    ASSERT_EQ(criteria.size(), 1u);
    auto* criterion = dynamic_cast<cpu::Criterion*>(criteria.front());
    ASSERT_NE(criterion, nullptr);

    cpu::Frame frame;
    cpu::Context context;
    ConvergenceMetrics metrics;
    const cpu::LoopState state{0, frame, context, metrics};
    metrics.residual = ccsd.tol();
    EXPECT_EQ(criterion->verdict(state), Verdict::Continue);
    metrics.residual = std::nextafter(ccsd.tol(), 0.0);
    EXPECT_EQ(criterion->verdict(state), Verdict::Converged);
}

TEST(CCSD, ForcesRejectsFrozenCoreBeforeSolve)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf};
    ccsd.set_frozen(1);
    cpu::Frame frame;
    try
    {
        ccsd.calc_forces(frame);
        FAIL() << "frozen-core forces must throw before a solve";
    }
    catch (const std::invalid_argument& e)
    {
        EXPECT_NE(std::string(e.what()).find("frozen-core"), std::string::npos);
    }
}

// PySCF 2.15.1, analytic gradient of cc.CCSD, HeH+ at 0.9 Å, conv_tol 1e-12.
// Neither the basis nor the charge is the default.
TEST(CCSD, ForcesBelongToTheBasisAndChargeOfTheReference)
{
    constexpr double pyscf_energy = -2.9256029557516365; // [Hartree]
    constexpr double pyscf_gradient_h = 0.0441186702229; // dE/dz of H [Hartree/Bohr]
    cpu::Frame frame(2);
    frame.span(kAtom_atomic_number)[0] = 2;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_z)[1] = 0.9;
    cpu::scf::RHF rhf{cpu::scf::BasisSet::Pople631G, /*charge=*/1};
    rhf.set_convergence(1e-10);
    const auto result = Ccsd{rhf}.calc_forces(frame);
    const double to_ev_ang = units::kHartreeInEv / units::kBohrInAngstrom;
    EXPECT_NEAR(result.energy, pyscf_energy * units::kHartreeInEv, 1e-7);
    EXPECT_NEAR(result.forces(1, 2), -pyscf_gradient_h * to_ev_ang, 1e-5);
    EXPECT_NEAR(result.forces(0, 2), pyscf_gradient_h * to_ev_ang, 1e-5);
    EXPECT_NEAR(result.forces(0, 0), 0.0, 1e-5);
}

TEST(CCSD, ForcesRejectPointCharges)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    rhf.set_point_charges({{0.0, 0.0, 5.0, 1.0}});
    cpu::Frame frame;
    EXPECT_THROW(Ccsd{rhf}.calc_forces(frame), std::invalid_argument);
}

TEST(CCSD, EomEeCcsdRejectsFrozenCoreBeforeSolve)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf};
    ccsd.set_frozen(1);
    cpu::Frame frame;
    EXPECT_THROW(ccsd.eom_ee_ccsd(frame), std::invalid_argument);
}

// ── CC2 ───────────────────────────────────────────────────────────────────

TEST(CC2, DefaultBudgetIsIterationCap)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Cc2 cc2{rhf};
    cc2.set_max_iter(40);
    EXPECT_EQ(cc2.default_budget(), 40);
}

TEST(CC2, ConvergedIsFalseBeforeRun)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Cc2 cc2{rhf};
    EXPECT_FALSE(cc2.converged());
}

// Singles vanish by symmetry in H2, so only a larger molecule tests the T1
// terms of the CC2 doubles under the excitation energies.
TEST(CC2, EomCc2RestsOnCc2EnergyWithSingles)
{
    // PySCF 2.15.1, rccsd.RCCSD with cc2 = True, H2O / STO-3G at this
    // geometry, conv_tol 1e-12.
    constexpr double pyscf_cc2 = -74.99869190887257; // [Hartree]
    cpu::Frame frame(3);
    const double y[3] = {0.0, 0.7572, -0.7572};
    const double z[3] = {0.1173, -0.4692, -0.4692};
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i == 0 ? 8 : 1;
        frame.span(kAtom_y)[i] = y[i];
        frame.span(kAtom_z)[i] = z[i];
    }
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    rhf.set_convergence(1e-12);
    EXPECT_NEAR(Cc2{rhf}.eom_cc2(frame).e_cc2_ha, pyscf_cc2, 1e-8);
}

TEST(CC2, PlanHoldsOneStagePerCcPhaseAndAmplitudeCriterion)
{
    static_assert(std::is_base_of_v<cpu::Driver<ATV::cc::Phase>, Cc2>, "cpu::scf::CC2 must be cpu::Driver<cc::Phase>");
    static_assert(std::is_base_of_v<cpu::DriverNode, Cc2>, "cpu::scf::CC2 must be a nestable DriverNode");
    static_assert(!std::is_base_of_v<cpu::HF, Cc2>, "cpu::scf::CC2 must not carry the HF tag");
    static_assert(!std::is_base_of_v<cpu::Component, Cc2>, "cpu::scf::CC2 must not be a Component");

    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Cc2 cc2{rhf};
    atv_test::scf::expect_plan_has_one_stage_per_phase(
        cc2,
        std::array<ATV::cc::Phase, 4>{ATV::cc::Phase::update, ATV::cc::Phase::mix, ATV::cc::Phase::energy,
                                      ATV::cc::Phase::check},
        std::array<const char*, 4>{"cc2_update", "cc2_mix", "cc2_energy", "cc2_check"}, "cc2_amplitude");
}

TEST(CCSD, ForcesRefusesUhfBeforeReferenceSolve)
{
    cpu::scf::UHF mf{cpu::scf::BasisSet::STO3G, 5, 4};
    cpu::scf::CCSD method{mf};
    cpu::Frame frame;
    EXPECT_FALSE(method.provides_force());
    EXPECT_FALSE(method.converged());
    EXPECT_THROW(method.calc_forces(frame), std::invalid_argument);
}
