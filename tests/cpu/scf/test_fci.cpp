#include <limits>
#include <utility>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/internal/casci_pack.h"
#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/fci_pack.h"

namespace
{
using namespace ATV::cpu::scf;

TEST(Fci, FciEnergyReturnsExactReferenceForFilledShell)
{
    internal::IntegralWorkspace ints;
    ints.Hcore = {{-2.0}};
    ints.ERI = {{{{1.0}}}};
    ints.V_nuc = 0;
    const SlaterDeterminant det{RealMatrix{{1.0}}, {0.0}, {1.0}, 1};
    const auto result = fci_energy(ints, det, -3.);
    EXPECT_EQ(result.e_fci, -3.);
    EXPECT_EQ(result.root_energies, std::vector<double>{-3.});
    EXPECT_EQ(result.multiplicities, std::vector<int>{1});
    EXPECT_EQ(result.e_corr, 0.);
    EXPECT_THROW(fci_energy(ints, det, -2.99), std::runtime_error);
}

TEST(Fci, FciEnergyRejectsMissingEriAndUnsupportedReferences)
{
    internal::IntegralWorkspace ints;
    const RealMatrix c{{1.0}};
    const SlaterDeterminant det{c, {0.0}, {1.0}, 1};
    EXPECT_THROW(fci_energy(ints, det, 0.), std::invalid_argument);
    ints.ERI = {{{{1.0}}}};
    const SlaterDeterminant open{c, {0.0}, {1.0}, 1, c, {0.0}, {0.0}, 0};
    EXPECT_THROW(fci_energy(ints, open, 0.), std::invalid_argument);
}

TEST(CiDiagnostics, CheckedFciResultRejectsInaccurateEigenpair)
{
    const CiDiagnostics state{2e-10, 2., 2.};
    EXPECT_THROW(state.checked_fci_result("FCI", 6, 225, 2, -7.1, -7.), std::runtime_error);
}

TEST(Fci, CasciEnergyIncludesFrozenCoreAndMatchesFullSpace)
{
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
    EXPECT_NEAR(casci_energy(ints, det, -4.5, 2, 4).e_casci, fci_energy(ints, det, -4.5).e_fci, 1e-12);
    const SlaterDeterminant pair{c, {-3., -1.}, {1., 0.}, 1};
    const auto empty = casci_energy(ints, pair, -3., 1, 0);
    EXPECT_EQ(empty.e_casci, -3.);
    EXPECT_EQ(empty.e_cas, 0.);
    EXPECT_EQ(empty.root_energies, std::vector<double>{-3.});
    EXPECT_EQ(empty.multiplicities, std::vector<int>{1});
    const auto full = fci_energy(ints, pair, -3., 4);
    const auto active = casci_energy(ints, pair, -3., 2, 2, nullptr, 4);
    EXPECT_EQ(full.root_energies, active.root_energies);
    EXPECT_EQ(full.multiplicities, active.multiplicities);
    internal::ExactJK cache;
    ints.n_basis = 2;
    cache.prepare(ints);
    ints.ERI = {};
    EXPECT_EQ(casci_energy(ints, det, -4.5, 1, 2, &cache).e_casci, result.e_casci);
    EXPECT_EQ(casci_energy(ints, pair, -3., 1, 2, &cache).e_casci, -3.);
}

TEST(Fci, CasciEnergyUsesSelectedFitEvenWithDenseIntegrals)
{
    internal::IntegralWorkspace ints;
    ints.n_basis = 2;
    ints.Hcore = {{-3., 0.}, {0., -1.}};
    ints.V_nuc = 2.;
    ints.ERI = xt::zeros<double>({2, 2, 2, 2});
    const RealMatrix c = xt::eye<double>(2);
    const RealMatrix pairs{{1.}, {.25}, {.25}, {.5}};
    const SlaterDeterminant filled{c, {-3., -1.}, {1., 1.}, 2};
    // Fitted core -3 plus 2(-1/16) + 1/4 for a filled window, versus -6 with zero ERIs.
    EXPECT_EQ(casci_energy(ints, filled, -6., 1, 2, std::cref(pairs)).e_casci, -2.875);
    const SlaterDeterminant empty{c, {-3., -1.}, {1., 0.}, 1};
    ints.ERI = {};
    EXPECT_EQ(casci_energy(ints, empty, -3., 1, 0, std::cref(pairs)).e_casci, -3.);
}

TEST(Fci, CasciEnergyShiftsEveryRootWithTheFrozenCore)
{
    internal::IntegralWorkspace ints;
    ints.Hcore = {{-3., 0., 0.}, {0., -1., 0.}, {0., 0., 1.}};
    ints.ERI = xt::zeros<double>({3, 3, 3, 3});
    ints.ERI(0, 0, 0, 0) = 1.;
    ints.ERI(0, 0, 1, 1) = ints.ERI(1, 1, 0, 0) = .25;
    ints.V_nuc = 2.;
    const RealMatrix c = xt::eye<double>(3);
    const SlaterDeterminant det{c, {-3., -1., 1.}, {1., 1., 0.}, 2};
    // Core shift -3, effective active levels -1 + 2(0.25) and 1 Ha.
    const auto result = casci_energy(ints, det, -4., 2, 2, nullptr, 4);
    EXPECT_EQ(result.root_energies, (std::vector<double>{-4., -2.5, -2.5, -1.}));
    EXPECT_EQ(result.multiplicities, (std::vector<int>{1, 1, 3, 1}));
    EXPECT_EQ(result.e_cas, -1.);
}

TEST(Fci, EnergyRejectsCountsOutsideTheDeterminantSector)
{
    internal::IntegralWorkspace ints;
    ints.ERI = {{{{1.}}}};
    const SlaterDeterminant det{RealMatrix{{1.}}, {0.}, {1.}, 1};
    for (int count : {-1, 0, 2})
    {
        EXPECT_THROW(fci_energy(ints, det, 0., count), std::invalid_argument);
        EXPECT_THROW(casci_energy(ints, det, 0., 1, 2, nullptr, count), std::invalid_argument);
    }
}

TEST(Fci, CasciEnergyRejectsInvalidActiveSpaces)
{
    internal::IntegralWorkspace ints;
    ints.ERI = {{{{1.}}}};
    const SlaterDeterminant det{RealMatrix{{1.}}, {0.}, {1.}, 1};
    for (auto [orbitals, electrons] :
         {std::pair{0, 2}, {-1, 2}, {1, -2}, {1, 1}, {1, 4}, {2, 4}, {2, 2}, {std::numeric_limits<int>::max(), 0}})
    {
        EXPECT_THROW(casci_energy(ints, det, 0., orbitals, electrons), std::invalid_argument);
    }
}
} // namespace
