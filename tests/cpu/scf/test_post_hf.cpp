/// @file tests/cpu/scf/test_post_hf.cpp
/// @brief Unit tests of the post-Hartree–Fock products of cpu/scf/post_hf.h:
///        `MP2`, `CASSCF`, `CCSD` and `CC2`.
///
/// Driver shape and argument handling only: what the constructors store and
/// reject, the capability flags a parent driver reads, the plan each
/// constructor builds, and the refusals that are raised before any solve.

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/electronic/aimd_method.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/post_hf.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/uhf.h"

#include "cpu/scf/driver_plan_helpers.h"

using namespace ATV;

namespace {

using Casscf = cpu::scf::CASSCF<cpu::scf::RHF>;
using Ccsd = cpu::scf::CCSD<cpu::scf::RHF>;
using Cc2 = cpu::scf::CC2<cpu::scf::RHF>;

} // namespace

// ── MP2 ───────────────────────────────────────────────────────────────────

TEST(MP2, RunPropagatesRefusalOfReferenceRun) {
    // Public wrapper configures CP; standalone reference run refuses it before
    // any integral/SCF work. MP2 still receives the supported concrete RHF type.
    cpu::electronic::CarParrinelloMethod<cpu::scf::RHF> cp(
        cpu::scf::RHF{cpu::scf::BasisSet::STO3G}, 400.0);
    auto& method = cp.method();
    cpu::scf::MP2<cpu::scf::RHF> mp2(method);
    cpu::Frame frame;
    EXPECT_THROW(mp2.run(frame), std::logic_error);
}

// ── CASSCF ────────────────────────────────────────────────────────────────

TEST(CASSCF, ConstructorDefaultsOrbitalToleranceAndMacroCap) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    rhf.tol = 1e-12;
    Casscf loose{rhf, /*ncas=*/2, /*nelecas=*/2};
    EXPECT_DOUBLE_EQ(loose.orb_tol, 1e-8);
    EXPECT_EQ(loose.max_macro, 50);
}

TEST(CASSCF, ConstructorStoresActiveSpaceToleranceAndMacroCap) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Casscf mc{rhf, /*ncas=*/2, /*nelecas=*/4, /*orb_tol=*/1e-6,
              /*max_macro=*/12};
    EXPECT_EQ(mc.ncas, 2);
    EXPECT_EQ(mc.nelecas, 4);
    EXPECT_DOUBLE_EQ(mc.orb_tol, 1e-6);
    EXPECT_EQ(mc.max_macro, 12);
}

TEST(CASSCF, ConstructorRejectsEmptyActiveSpace) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    EXPECT_THROW(Casscf(rhf, /*ncas=*/0, /*nelecas=*/2), std::invalid_argument);
}

TEST(CASSCF, ConstructorChecksEnsembleWeights) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    for (const auto& w : std::vector<std::vector<double>>{
             {}, {1.1, -0.1}, {0.5}, {NAN}, {INFINITY}})
        EXPECT_THROW(Casscf(rhf, 2, 2, w), std::invalid_argument);
    EXPECT_NO_THROW(Casscf(rhf, 2, 2, {1., 0.}));
    EXPECT_NO_THROW(Casscf(rhf, 2, 2, {1.}));
}

TEST(CASSCF, ProvidesEnergyIsTrue) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Casscf mc{rhf, /*ncas=*/2, /*nelecas=*/4, /*orb_tol=*/1e-6,
              /*max_macro=*/12};
    EXPECT_TRUE(mc.provides_energy());
}

TEST(CASSCF, ProvidesForceIsFalse) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Casscf mc{rhf, /*ncas=*/2, /*nelecas=*/4, /*orb_tol=*/1e-6,
              /*max_macro=*/12};
    EXPECT_FALSE(mc.provides_force());
}

TEST(CASSCF, RequiresFullFrameIsTrue) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Casscf mc{rhf, /*ncas=*/2, /*nelecas=*/4, /*orb_tol=*/1e-6,
              /*max_macro=*/12};
    EXPECT_TRUE(mc.requires_full_frame());
}

TEST(CASSCF, DefaultBudgetIsMacroCap) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Casscf mc{rhf, /*ncas=*/2, /*nelecas=*/4, /*orb_tol=*/1e-6,
              /*max_macro=*/12};
    EXPECT_EQ(mc.default_budget(), mc.max_macro);
}

TEST(CASSCF, ConvergedIsFalseBeforeRun) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Casscf mc{rhf, /*ncas=*/2, /*nelecas=*/4, /*orb_tol=*/1e-6,
              /*max_macro=*/12};
    EXPECT_FALSE(mc.converged());
}

TEST(CASSCF, PlanHoldsOneStagePerMcPhaseAndOrbitalCriterion) {
    static_assert(std::is_base_of_v<cpu::Driver<ATV::mc::Phase>, Casscf>,
                  "cpu::scf::CASSCF must be cpu::Driver<mc::Phase>");
    static_assert(std::is_base_of_v<cpu::DriverNode, Casscf>,
                  "cpu::scf::CASSCF must be a nestable DriverNode");
    static_assert(!std::is_base_of_v<cpu::HF, Casscf>,
                  "cpu::scf::CASSCF must not carry the HF tag");
    static_assert(!std::is_base_of_v<cpu::Component, Casscf>,
                  "cpu::scf::CASSCF must not be a Component");

    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Casscf mc{rhf, /*ncas=*/2, /*nelecas=*/4, /*orb_tol=*/1e-6,
              /*max_macro=*/12};
    atv_test::scf::expect_plan_has_one_stage_per_phase(
        mc,
        std::array<ATV::mc::Phase, 4>{
            ATV::mc::Phase::rotate, ATV::mc::Phase::casci,
            ATV::mc::Phase::gradient, ATV::mc::Phase::check},
        std::array<const char*, 4>{"casscf_rotate", "casscf_casci",
                                   "casscf_gradient", "casscf_check"},
        "casscf_orbital");
}

// ── CCSD ──────────────────────────────────────────────────────────────────

TEST(CCSD, ConstructorStoresDiisFrozenCoreToleranceAndIterationCap) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf, /*diis=*/false, /*frozen=*/1, /*tol=*/1e-8,
              /*max_iter=*/40};
    EXPECT_FALSE(ccsd.diis);
    EXPECT_EQ(ccsd.frozen, 1);
    EXPECT_DOUBLE_EQ(ccsd.tol, 1e-8);
    EXPECT_EQ(ccsd.max_iter, 40);
}

TEST(CCSD, ProvidesEnergyIsTrue) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf, /*diis=*/false, /*frozen=*/1, /*tol=*/1e-8,
              /*max_iter=*/40};
    EXPECT_TRUE(ccsd.provides_energy());
}

TEST(CCSD, ProvidesForceIsTrue) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf, /*diis=*/false, /*frozen=*/1, /*tol=*/1e-8,
              /*max_iter=*/40};
    EXPECT_TRUE(ccsd.provides_force());
}

TEST(CCSD, RequiresFullFrameIsTrue) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf, /*diis=*/false, /*frozen=*/1, /*tol=*/1e-8,
              /*max_iter=*/40};
    EXPECT_TRUE(ccsd.requires_full_frame());
}

TEST(CCSD, DefaultBudgetIsIterationCap) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf, /*diis=*/false, /*frozen=*/1, /*tol=*/1e-8,
              /*max_iter=*/40};
    EXPECT_EQ(ccsd.default_budget(), ccsd.max_iter);
}

TEST(CCSD, ConvergedIsFalseBeforeRun) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf, /*diis=*/false, /*frozen=*/1, /*tol=*/1e-8,
              /*max_iter=*/40};
    EXPECT_FALSE(ccsd.converged());
}

TEST(CCSD, PlanHoldsOneStagePerCcPhaseAndAmplitudeCriterion) {
    static_assert(std::is_base_of_v<cpu::Driver<ATV::cc::Phase>, Ccsd>,
                  "cpu::scf::CCSD must be cpu::Driver<cc::Phase>");
    static_assert(std::is_base_of_v<cpu::DriverNode, Ccsd>,
                  "cpu::scf::CCSD must be a nestable DriverNode");
    static_assert(!std::is_base_of_v<cpu::HF, Ccsd>,
                  "cpu::scf::CCSD must not carry the HF tag");
    static_assert(!std::is_base_of_v<cpu::Component, Ccsd>,
                  "cpu::scf::CCSD must not be a Component");

    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf, /*diis=*/false, /*frozen=*/1, /*tol=*/1e-8,
              /*max_iter=*/40};
    atv_test::scf::expect_plan_has_one_stage_per_phase(
        ccsd,
        std::array<ATV::cc::Phase, 4>{
            ATV::cc::Phase::update, ATV::cc::Phase::mix, ATV::cc::Phase::energy,
            ATV::cc::Phase::check},
        std::array<const char*, 4>{"ccsd_update", "ccsd_mix", "ccsd_energy",
                                   "ccsd_check"},
        "ccsd_amplitude");
}

TEST(AmplitudeConverged, VerdictRequiresResidualStrictlyBelowTolerance) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf, true, 0, 1e-8};
    const auto& criteria = ccsd.plan().lifecycle_only;
    ASSERT_EQ(criteria.size(), 1u);
    auto* criterion = dynamic_cast<cpu::Criterion*>(criteria.front());
    ASSERT_NE(criterion, nullptr);

    cpu::Frame frame;
    cpu::Context context;
    ConvergenceMetrics metrics;
    const cpu::LoopState state{0, frame, context, metrics};
    metrics.residual = ccsd.tol;
    EXPECT_EQ(criterion->verdict(state), Verdict::Continue);
    metrics.residual = std::nextafter(ccsd.tol, 0.0);
    EXPECT_EQ(criterion->verdict(state), Verdict::Converged);
}

TEST(CCSD, ForcesRejectsFrozenCoreBeforeSolve) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf, /*diis=*/false, /*frozen=*/1, /*tol=*/1e-8,
              /*max_iter=*/40};
    cpu::Frame frame;
    try {
        ccsd.forces(frame);
        FAIL() << "frozen-core forces must throw before a solve";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("frozen-core"), std::string::npos);
    }
}

TEST(CCSD, EomEeCcsdRejectsFrozenCoreBeforeSolve) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Ccsd ccsd{rhf, /*diis=*/true, /*frozen=*/1};
    cpu::Frame frame;
    EXPECT_THROW(ccsd.eom_ee_ccsd(frame), std::invalid_argument);
}

// ── CC2 ───────────────────────────────────────────────────────────────────

TEST(CC2, ConstructorStoresDiisToleranceAndIterationCap) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Cc2 cc2{rhf, /*diis=*/false, /*tol=*/1e-8, /*max_iter=*/40};
    EXPECT_FALSE(cc2.diis);
    EXPECT_DOUBLE_EQ(cc2.tol, 1e-8);
    EXPECT_EQ(cc2.max_iter, 40);
}

TEST(CC2, ProvidesEnergyIsTrue) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Cc2 cc2{rhf, /*diis=*/false, /*tol=*/1e-8, /*max_iter=*/40};
    EXPECT_TRUE(cc2.provides_energy());
}

TEST(CC2, ProvidesForceIsFalse) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Cc2 cc2{rhf, /*diis=*/false, /*tol=*/1e-8, /*max_iter=*/40};
    EXPECT_FALSE(cc2.provides_force());
}

TEST(CC2, RequiresFullFrameIsTrue) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Cc2 cc2{rhf, /*diis=*/false, /*tol=*/1e-8, /*max_iter=*/40};
    EXPECT_TRUE(cc2.requires_full_frame());
}

TEST(CC2, DefaultBudgetIsIterationCap) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Cc2 cc2{rhf, /*diis=*/false, /*tol=*/1e-8, /*max_iter=*/40};
    EXPECT_EQ(cc2.default_budget(), cc2.max_iter);
}

TEST(CC2, ConvergedIsFalseBeforeRun) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Cc2 cc2{rhf, /*diis=*/false, /*tol=*/1e-8, /*max_iter=*/40};
    EXPECT_FALSE(cc2.converged());
}

// Singles vanish by symmetry in H2, so only a larger molecule tests the T1
// terms of the CC2 doubles under the excitation energies.
TEST(CC2, EomCc2RestsOnCc2EnergyWithSingles) {
    // PySCF 2.15.1, rccsd.RCCSD with cc2 = True, H2O / STO-3G at this
    // geometry, conv_tol 1e-12.
    constexpr double pyscf_cc2 = -74.99869190887257; // [Hartree]
    cpu::Frame frame(3);
    const double y[3] = {0.0, 0.7572, -0.7572};
    const double z[3] = {0.1173, -0.4692, -0.4692};
    for (int i = 0; i < 3; ++i) {
        frame.span(kAtom_atomic_number)[i] = i == 0 ? 8 : 1;
        frame.span(kAtom_y)[i] = y[i];
        frame.span(kAtom_z)[i] = z[i];
    }
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    rhf.tol = 1e-12;
    EXPECT_NEAR(Cc2{rhf}.eom_cc2(frame).e_cc2_ha, pyscf_cc2, 1e-8);
}

TEST(CC2, PlanHoldsOneStagePerCcPhaseAndAmplitudeCriterion) {
    static_assert(std::is_base_of_v<cpu::Driver<ATV::cc::Phase>, Cc2>,
                  "cpu::scf::CC2 must be cpu::Driver<cc::Phase>");
    static_assert(std::is_base_of_v<cpu::DriverNode, Cc2>,
                  "cpu::scf::CC2 must be a nestable DriverNode");
    static_assert(!std::is_base_of_v<cpu::HF, Cc2>,
                  "cpu::scf::CC2 must not carry the HF tag");
    static_assert(!std::is_base_of_v<cpu::Component, Cc2>,
                  "cpu::scf::CC2 must not be a Component");

    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    Cc2 cc2{rhf, /*diis=*/false, /*tol=*/1e-8, /*max_iter=*/40};
    atv_test::scf::expect_plan_has_one_stage_per_phase(
        cc2,
        std::array<ATV::cc::Phase, 4>{
            ATV::cc::Phase::update, ATV::cc::Phase::mix, ATV::cc::Phase::energy,
            ATV::cc::Phase::check},
        std::array<const char*, 4>{"cc2_update", "cc2_mix", "cc2_energy",
                                   "cc2_check"},
        "cc2_amplitude");
}

TEST(CCSD, ConstructorRejectsUnrestrictedFrozenCoreAndInvalidBudget) {
    cpu::scf::UHF mf{cpu::scf::BasisSet::STO3G, 5, 4};
    using Method = cpu::scf::CCSD<cpu::scf::UHF>;
    EXPECT_THROW((Method{mf, true, 1}), std::invalid_argument);
    EXPECT_THROW((Method{mf, true, 0, 1e-10, 0}), std::invalid_argument);
    EXPECT_THROW((Method{mf, true, 0, NAN}), std::invalid_argument);
}

TEST(CCSD, ForcesRefusesUhfBeforeReferenceSolve) {
    cpu::scf::UHF mf{cpu::scf::BasisSet::STO3G, 5, 4};
    cpu::scf::CCSD method{mf};
    cpu::Frame frame;
    EXPECT_FALSE(method.provides_force());
    EXPECT_FALSE(method.converged());
    EXPECT_THROW(method.forces(frame), std::invalid_argument);
}
