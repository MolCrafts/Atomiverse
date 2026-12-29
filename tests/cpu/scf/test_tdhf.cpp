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
#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/xc/xc_functional.h"

#include "../../../examples/extensions/xc/scaled_slater.h"

using namespace ATV;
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
