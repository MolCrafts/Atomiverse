/// @file tests/cpu/scf/test_tdhf.cpp
/// @brief Unit tests of cpu/scf/tdhf.h: the admission checks `TDA::solve()` and
///        `TDDFT::solve()` distinguish unsupported kernels from missing results.

#ifdef ATV_HAS_HF

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/internal/excited_states_result.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "cpu/scf/mean_field_helpers.h"
#include "support/reference.h"

#include "../../../examples/extensions/xc/scaled_slater.h"

using namespace ATV;

TEST(ExcitedStatesResult, ConvertsNormalizedWaterSinglets)
{
    using namespace cpu::scf;
    // PySCF 2.15.1, make_h2o(), Cartesian STO-3G, RKS(HF) 1e-11/1e-9.
    // GWExact, all dRPA poles, eta=1e-8, MO ERI Cholesky at 1e-13.
    // BSE.kernel("s"), init_ntri=10, residue_thresh=1e-18: exci [Ha], X,Y
    // in a*n_occ+i order. get_oscillator_strength() returns dipoles and f.
    atv_test::Reference pins("water_bse_moments");
    RealMatrix coefficients;
    RealMatrix orbital;
    pins(coefficients, orbital);
    const SlaterDeterminant det(coefficients, xt::view(orbital, xt::all(), 0), {1., 1., 1., 1., 1., 0., 0.}, 5);
    const cpu::scf::internal::IntegralWorkspace ints{atv_test::scf::make_h2o(), BasisSet::STO3G};
    for (bool tda : {false, true})
    {
        cpu::scf::internal::TDHFPack::Roots roots;
        RealMatrix omega;
        RealMatrix moments;
        RealMatrix strengths;
        pins(omega, roots.X, roots.Y, moments, strengths);
        roots.omega = xt::view(omega, xt::all(), 0);
        const auto result =
            cpu::scf::internal::excited_states_result(det, ints.view(), roots, ExcitationChannel::singlet, tda);
        for (int k = 0; k < 5; ++k)
        {
            double norm2 = 0.;
            for (int axis = 0; axis < 3; ++axis)
            {
                const double mu = result.transition_dipole_au(k, axis);
                EXPECT_NEAR(mu, moments(k, axis), 1e-6);
                norm2 += mu * mu;
            }
            EXPECT_NEAR(result.oscillator_strength[k], strengths(k, 0), 1e-6);
            EXPECT_NEAR(result.oscillator_strength[k], 2. / 3. * roots.omega(k) * norm2, 1e-14);
        }
    }
}

TEST(TDA, NacVectorsRejectsInvalidPairBeforeSolve)
{
    cpu::scf::RHF rhf(cpu::scf::BasisSet::STO3G);
    cpu::scf::TDA<cpu::scf::RHF> cis{rhf};
    cpu::Frame frame;
    EXPECT_THROW(cis.nac_vectors(frame, 0, 0), std::invalid_argument);
    EXPECT_THROW(cis.nac_vectors(frame, -1, 0), std::invalid_argument);
}

TEST(TDA, ForcesRejectsInvalidArgumentsBeforeReference)
{
    cpu::Frame frame;
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    cpu::scf::TDA<cpu::scf::RHF> td{rhf};
    EXPECT_THROW(td.calc_forces(frame, -1), std::invalid_argument);
    EXPECT_THROW(td.calc_forces(frame, std::numeric_limits<int>::max()), std::invalid_argument);
    EXPECT_THROW(td.calc_forces(frame, 0, 0, false), std::invalid_argument);
    rhf.set_periodic(true);
    EXPECT_THROW(td.calc_forces(frame), std::invalid_argument);
}

TEST(TDA, RunRejectsTauDependentRangeSeparatedHybrid)
{
    cpu::scf::RKS method(cpu::scf::BasisSet::STO3G, cpu::xc::XCType::WB97M);
    EXPECT_THROW(static_cast<void>(cpu::scf::TDA<cpu::scf::RKS>{method}.solve(1)), std::invalid_argument);
}

// ScaledSlater supports energy and first derivatives only: rejected before
// any response solve.
TEST(TDA, RunRejectsProviderWithoutSecondOrderKernel)
{
    cpu::scf::UKS uks(cpu::scf::BasisSet::STO3G, 9, 7, std::make_shared<xc_example::ScaledSlater>());
    EXPECT_THROW(static_cast<void>(cpu::scf::TDA<cpu::scf::UKS>{uks}.solve(1)), std::invalid_argument);
    cpu::scf::RKS method(cpu::scf::BasisSet::STO3G, std::make_shared<xc_example::ScaledSlater>());
    EXPECT_THROW(static_cast<void>(cpu::scf::TDA<cpu::scf::RKS>{method}.solve(1)), std::invalid_argument);
}

TEST(TDA, RunRejectsReferenceThatHasNotRun)
{
    cpu::scf::UKS uks(cpu::scf::BasisSet::STO3G, 9, 7);
    EXPECT_THROW(static_cast<void>(cpu::scf::TDA<cpu::scf::UKS>{uks}.solve(1)), std::runtime_error);
    cpu::scf::UHF uhf(cpu::scf::BasisSet::STO3G, 1, 0);
    EXPECT_THROW(static_cast<void>(cpu::scf::TDA<cpu::scf::UHF>{uhf}.solve(1)), std::runtime_error);
    for (auto xc : {cpu::xc::XCType::PBE, cpu::xc::XCType::CAMB3LYP})
    {
        cpu::scf::RKS method(cpu::scf::BasisSet::STO3G, xc);
        using cpu::scf::ExcitationChannel;
        for (auto ch : {ExcitationChannel::singlet, ExcitationChannel::triplet})
            EXPECT_THROW(static_cast<void>(cpu::scf::TDA<cpu::scf::RKS>{method}.solve(1, ch)), std::runtime_error);
    }
}

TEST(TDDFT, CalcForcesRejectsExchangeOverride)
{
    cpu::Frame frame;
    cpu::scf::UKS mf(cpu::scf::BasisSet::STO3G, 5, 4, cpu::xc::XCType::LSDA, 1);
    mf.set_exact_exchange(0.25);
    const cpu::scf::TDDFT<cpu::scf::UKS> td{mf};
    EXPECT_THROW(static_cast<void>(td.calc_forces(frame)), std::invalid_argument);
}

TEST(SfTDA, SolveRejectsMissingReference)
{
    cpu::scf::UHF uhf(cpu::scf::BasisSet::STO3G, 1, 0);
    EXPECT_THROW(static_cast<void>(cpu::scf::SfTDA<cpu::scf::UHF>{uhf}.solve(1)), std::runtime_error);
}

TEST(SfTDHF, SolveRejectsMissingReference)
{
    cpu::scf::UHF uhf(cpu::scf::BasisSet::STO3G, 1, 0);
    EXPECT_THROW(static_cast<void>(cpu::scf::SfTDHF<cpu::scf::UHF>{uhf}.solve(1)), std::runtime_error);
}

TEST(TDDFT, RunRejectsRangeSeparatedHybridBeforeReference)
{
    cpu::scf::RKS method(cpu::scf::BasisSet::STO3G, cpu::xc::XCType::CAMB3LYP);
    using cpu::scf::ExcitationChannel;
    for (ExcitationChannel ch : {ExcitationChannel::singlet, ExcitationChannel::triplet})
    {
        EXPECT_THROW(static_cast<void>(cpu::scf::TDDFT<cpu::scf::RKS>{method}.solve(1, ch)), std::invalid_argument);
    }
}

TEST(TDDFT, RunRejectsProviderWithoutSecondOrderKernel)
{
    cpu::scf::RKS method(cpu::scf::BasisSet::STO3G, std::make_shared<xc_example::ScaledSlater>());
    EXPECT_THROW(static_cast<void>(cpu::scf::TDDFT<cpu::scf::RKS>{method}.solve(1)), std::invalid_argument);
}

TEST(TDDFT, CvsRequiresSolvedReference)
{
    cpu::scf::RKS method(cpu::scf::BasisSet::STO3G, cpu::xc::XCType::PBE);
    EXPECT_THROW(static_cast<void>(cpu::scf::TDDFT<cpu::scf::RKS>{method}.cvs(1, 1)), std::runtime_error);
}

TEST(TDDFT, RewRejectsRangeSeparatedHybridBeforeReference)
{
    cpu::scf::RKS method(cpu::scf::BasisSet::STO3G, cpu::xc::XCType::CAMB3LYP);
    EXPECT_THROW(static_cast<void>(cpu::scf::TDDFT<cpu::scf::RKS>{method}.rew(1, 0., 10.)), std::invalid_argument);
}

#endif // ATV_HAS_HF
