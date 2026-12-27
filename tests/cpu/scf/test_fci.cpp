#include <limits>
#include <utility>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/internal/casci_pack.h"
#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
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

TEST(CiDiagnostics, CheckedFciResultRejectsInaccurateEigenpair) {
    const CiDiagnostics state{2e-10, 2., 2.};
    EXPECT_THROW(state.checked_fci_result("FCI", 6, 225, 2, -7.1, -7.),
                 std::runtime_error);
}

TEST(Fci, CasciEnergyIncludesFrozenCoreAndMatchesFullSpace) {
    internal::IntegralWorkspace ints;
    ints.Hcore = {{-3., 0.}, {0., -1.}};
    ints.ERI = xt::zeros<double>({2, 2, 2, 2});
    ints.ERI(0, 0, 0, 0) = 1.;
    ints.ERI(1, 1, 1, 1) = 0.5;
    ints.V_nuc = 2.;
    const RealMatrix c{{1., 0.}, {0., 1.}};
    const SlaterDeterminant det{c, {-3., -1.}, {1., 1.}, 2};
    // Frozen shift = 2 - 6 + 1 = -3 Ha. Active pair = -2 + 0.5.
    const auto result = casci_energy(ints, det, -4.5, 1, 2);
    EXPECT_EQ(result.ncore, 1);
    EXPECT_EQ(result.e_cas, -1.5);
    EXPECT_EQ(result.e_casci, -4.5);
    EXPECT_EQ(result.e_corr, 0.);
    EXPECT_NEAR(casci_energy(ints, det, -4.5, 2, 4).e_casci,
                fci_energy(ints, det, -4.5).e_fci, 1e-12);
    const SlaterDeterminant pair{c, {-3., -1.}, {1., 0.}, 1};
    const auto empty = casci_energy(ints, pair, -3., 1, 0);
    EXPECT_EQ(empty.e_casci, -3.);
    EXPECT_EQ(empty.e_cas, 0.);
    internal::ExactJK cache;
    ints.n_basis = 2;
    cache.prepare(ints);
    ints.ERI = {};
    EXPECT_EQ(casci_energy(ints, det, -4.5, 1, 2, &cache).e_casci,
              result.e_casci);
    EXPECT_EQ(casci_energy(ints, pair, -3., 1, 2, &cache).e_casci, -3.);
}

TEST(Fci, CasciEnergyRejectsInvalidActiveSpaces) {
    internal::IntegralWorkspace ints;
    ints.ERI = {{{{1.}}}};
    const SlaterDeterminant det{RealMatrix{{1.}}, {0.}, {1.}, 1};
    for (auto [orbitals, electrons] : {std::pair{0, 2},
                                       {-1, 2},
                                       {1, -2},
                                       {1, 1},
                                       {1, 4},
                                       {2, 4},
                                       {2, 2},
                                       {std::numeric_limits<int>::max(), 0}}) {
        EXPECT_THROW(casci_energy(ints, det, 0., orbitals, electrons),
                     std::invalid_argument);
    }
}
} // namespace
