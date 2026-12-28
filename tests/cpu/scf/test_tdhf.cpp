/// @file tests/cpu/scf/test_tdhf.cpp
/// @brief Unit tests of cpu/scf/tdhf.h: the admission checks `TDA::run()` and
///        `TDDFT::run()` raise before touching the reference — a
///        range-separated hybrid (CAM-B3LYP) has no response kernel and is
///        rejected first, and so is an external XC provider without a
///        second-order kernel; a supported functional whose reference has not
///        run has no result to respond to.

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
TEST(TDA, NacVectorsRejectsInvalidPairBeforeSolve) {
    cpu::scf::RHF rhf(cpu::scf::BasisSet::STO3G);
    cpu::scf::TDA<cpu::scf::RHF> cis{rhf};
    cpu::Frame frame;
    EXPECT_THROW(cis.nac_vectors(frame, 0, 0), std::invalid_argument);
    EXPECT_THROW(cis.nac_vectors(frame, -1, 0), std::invalid_argument);
}

TEST(TDA, ForcesRejectsInvalidArgumentsBeforeReference) {
    cpu::Frame frame;
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    cpu::scf::TDA<cpu::scf::RHF> td{rhf};
    EXPECT_THROW(td.forces(frame, -1), std::invalid_argument);
    EXPECT_THROW(td.forces(frame, std::numeric_limits<int>::max()),
                 std::invalid_argument);
    EXPECT_THROW(td.forces(frame, 0, 0, false), std::invalid_argument);
    rhf.periodic = true;
    EXPECT_THROW(td.forces(frame), std::invalid_argument);
}

// The range-separated guard fires before the missing-reference check (an
// unrun method would otherwise throw runtime_error).
TEST(TDA, RunRejectsRangeSeparatedHybridBeforeReference) {
    cpu::scf::RKS method(cpu::scf::BasisSet::STO3G, cpu::xc::XCType::CAMB3LYP);
    using cpu::scf::ExcitationChannel;
    for (ExcitationChannel ch :
         {ExcitationChannel::singlet, ExcitationChannel::triplet}) {
        try {
            (void)cpu::scf::TDA<cpu::scf::RKS>{method}.run(1, ch);
            FAIL() << "TDA<RKS> accepted CAM-B3LYP";
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("range-separated"),
                      std::string::npos);
        }
    }
}

// ScaledSlater supports energy and first derivatives only: rejected before
// any response solve.
TEST(TDA, RunRejectsProviderWithoutSecondOrderKernel) {
    cpu::scf::UKS uks(cpu::scf::BasisSet::STO3G, 9, 7,
                      std::make_shared<xc_example::ScaledSlater>());
    EXPECT_THROW((cpu::scf::TDA<cpu::scf::UKS>{uks}.run(1)),
                 std::invalid_argument);
    cpu::scf::RKS method(cpu::scf::BasisSet::STO3G,
                         std::make_shared<xc_example::ScaledSlater>());
    EXPECT_THROW((cpu::scf::TDA<cpu::scf::RKS>{method}.run(1)),
                 std::invalid_argument);
}

TEST(TDA, RunRejectsReferenceThatHasNotRun) {
    cpu::scf::UKS uks(cpu::scf::BasisSet::STO3G, 9, 7);
    EXPECT_THROW((cpu::scf::TDA<cpu::scf::UKS>{uks}.run(1)),
                 std::runtime_error);
    cpu::scf::UHF uhf(cpu::scf::BasisSet::STO3G, 1, 0);
    EXPECT_THROW((cpu::scf::TDA<cpu::scf::UHF>{uhf}.run(1)),
                 std::runtime_error);
    cpu::scf::RKS pbe(cpu::scf::BasisSet::STO3G, cpu::xc::XCType::PBE);
    using cpu::scf::ExcitationChannel;
    for (auto ch : {ExcitationChannel::singlet, ExcitationChannel::triplet})
        EXPECT_THROW((cpu::scf::TDA<cpu::scf::RKS>{pbe}.run(1, ch)),
                     std::runtime_error);
}

TEST(TDDFT, RunRejectsRangeSeparatedHybridBeforeReference) {
    cpu::scf::RKS method(cpu::scf::BasisSet::STO3G, cpu::xc::XCType::CAMB3LYP);
    using cpu::scf::ExcitationChannel;
    for (ExcitationChannel ch :
         {ExcitationChannel::singlet, ExcitationChannel::triplet}) {
        EXPECT_THROW((cpu::scf::TDDFT<cpu::scf::RKS>{method}.run(1, ch)),
                     std::invalid_argument);
    }
}

TEST(TDDFT, RunRejectsProviderWithoutSecondOrderKernel) {
    cpu::scf::RKS method(cpu::scf::BasisSet::STO3G,
                         std::make_shared<xc_example::ScaledSlater>());
    EXPECT_THROW((cpu::scf::TDDFT<cpu::scf::RKS>{method}.run(1)),
                 std::invalid_argument);
}

TEST(TDDFT, CvsRequiresSolvedReference) {
    cpu::scf::RKS method(cpu::scf::BasisSet::STO3G, cpu::xc::XCType::PBE);
    EXPECT_THROW((cpu::scf::TDDFT<cpu::scf::RKS>{method}.cvs(1, 1)),
                 std::runtime_error);
}

TEST(TDDFT, RewRejectsRangeSeparatedHybridBeforeReference) {
    cpu::scf::RKS method(cpu::scf::BasisSet::STO3G, cpu::xc::XCType::CAMB3LYP);
    EXPECT_THROW((cpu::scf::TDDFT<cpu::scf::RKS>{method}.rew(1, 0., 10.)),
                 std::invalid_argument);
}

#endif // ATV_HAS_HF
