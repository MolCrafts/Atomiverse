/// @file tests/cpu/scf/test_response.cpp
/// @brief Unit tests of cpu/scf/response.h: response methods refuse to analyse a
///        reference method that has not run.

#ifdef ATV_HAS_HF

#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/response.h"
#include "atomiverse/cpu/scf/rhf.h"

using namespace ATV;

TEST(Polarizability, RunRejectsReferenceThatHasNotRun) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    EXPECT_THROW(cpu::scf::Polarizability<cpu::scf::RHF>{rhf}.run(),
                 std::runtime_error);
}

TEST(Stability, RunRejectsReferenceThatHasNotRun) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    using Stab = cpu::scf::Stability<cpu::scf::RHF>;
    EXPECT_THROW(Stab{rhf}.run(), std::runtime_error);
}

#endif // ATV_HAS_HF
