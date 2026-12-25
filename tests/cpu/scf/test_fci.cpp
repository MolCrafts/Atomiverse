#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/internal/fci_pack.h"

namespace {
using namespace ATV::cpu::scf;

TEST(Fci, FciEnergyReturnsExactReferenceForFilledShell) {
    internal::IntegralWorkspace ints;
    ints.Hcore = {{-2.0}};
    ints.ERI = {{{{1.0}}}};
    ints.V_nuc = 0;
    const SlaterDeterminant det{RealMatrix{{1.0}}, {0.0}, {1.0}, 1};
    const auto result = fci_energy(ints, det, -3.);
    EXPECT_EQ(result.e_fci, -3.);
    EXPECT_EQ(result.e_corr, 0.);
    EXPECT_THROW(fci_energy(ints, det, -2.99), std::runtime_error);
}

TEST(Fci, FciHamiltonianRejectsMissingEriAndUnsupportedReferences) {
    internal::IntegralWorkspace ints;
    const RealMatrix c{{1.0}};
    const SlaterDeterminant det{c, {0.0}, {1.0}, 1};
    EXPECT_THROW(fci_hamiltonian(ints, det), std::invalid_argument);
    ints.ERI = {{{{1.0}}}};
    const SlaterDeterminant open{c, {0.0}, {1.0}, 1, c, {0.0}, {0.0}, 0};
    EXPECT_THROW(fci_hamiltonian(ints, open), std::invalid_argument);
    EXPECT_THROW(fci_energy(ints, open, 0.), std::invalid_argument);
}
} // namespace
