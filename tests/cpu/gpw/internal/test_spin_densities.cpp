/// @file tests/cpu/gpw/internal/test_spin_densities.cpp
/// @brief Unit tests of `spin_squared` (cpu/gpw/internal/spin_densities.h) on
///        two basis functions with a known overlap.
#include <array>
#include <complex>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/spin_densities.h"

namespace
{

using ATV::cpu::gpw::internal::CplxMatrix;
using ATV::cpu::gpw::internal::spin_squared;
using ATV::cpu::linalg::RealMatrix;
using Cplx = std::complex<double>;

} // namespace

// One electron per spin in two orbitals of overlap s: ⟨S²⟩ = 1 − s².
TEST(SpinSquared, SubtractsTheOverlapOfTheSpins)
{
    const RealMatrix first{{1.0, 0.0}, {0.0, 0.0}};
    const RealMatrix second{{0.0, 0.0}, {0.0, 1.0}};
    const RealMatrix none{{0.0, 0.0}, {0.0, 0.0}};
    const RealMatrix S{{1.0, 0.6}, {0.6, 1.0}};
    const std::array one{1.0};
    EXPECT_NEAR(spin_squared<RealMatrix>({&first, 1}, {&second, 1}, {&S, 1}, one), 0.64, 1e-14);
    EXPECT_NEAR(spin_squared<RealMatrix>({&first, 1}, {&first, 1}, {&S, 1}, one), 0.0, 1e-14);
    EXPECT_NEAR(spin_squared<RealMatrix>({&first, 1}, {&none, 1}, {&S, 1}, one), 0.75, 1e-14);
}

// The mean over the mesh: 1 − ¼·0.6² − ¾·0.2². The Bloch phase drops out.
TEST(SpinSquared, WeightsTheKPoints)
{
    const CplxMatrix first{{Cplx{1.0}, Cplx{}}, {Cplx{}, Cplx{}}};
    const CplxMatrix second{{Cplx{}, Cplx{}}, {Cplx{}, Cplx{1.0}}};
    const Cplx s1 = std::polar(0.6, 0.7);
    const Cplx s2 = std::polar(0.2, -1.1);
    const std::vector<CplxMatrix> S{CplxMatrix{{Cplx{1.0}, s1}, {std::conj(s1), Cplx{1.0}}},
                                    CplxMatrix{{Cplx{1.0}, s2}, {std::conj(s2), Cplx{1.0}}}};
    const std::vector<CplxMatrix> alpha(2, first);
    const std::vector<CplxMatrix> beta(2, second);
    EXPECT_NEAR(spin_squared<CplxMatrix>(alpha, beta, S, std::array{0.25, 0.75}), 0.88, 1e-14);
}
