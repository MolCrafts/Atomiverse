#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/rt_propagator.h"
#include <gtest/gtest.h>
#include <numbers>
namespace
{
using namespace ATV::cpu::scf;
using Complex = std::complex<double>;
using internal::RTMatrix;
struct RTPropagator : testing::Test
{
    RealMatrix c = {{1., 0.}, {0., 1.}};
    xt::xtensor<double, 2> core = {{0., 1.}, {1., 0.}};
    xt::xtensor<double, 4> eri = xt::zeros<double>({2, 2, 2, 2});
    SlaterDeterminant det{c, {0., 1.}, {1., 0.}, 1};
    SlaterDeterminant uhf{c, {0., 1.}, {1., 0.}, 1, c, {0., 1.}, {1., 0.}, 1};
    internal::RTPropagator rt{det, core, eri};
    std::array<RTMatrix, 1> density{rt.density(0)};
    const RTMatrix& h = rt.hamiltonian(0);
};

TEST_F(RTPropagator, FockRetainsImaginaryExchange)
{
    eri(0, 0, 1, 1) = eri(1, 1, 0, 0) = .6;
    density[0](0, 0) = density[0](1, 1) = 1.;
    density[0](0, 1) = Complex(0, 1);
    density[0](1, 0) = Complex(0, -1);
    rt.fock(density);
    EXPECT_EQ(h(0, 1), Complex(1, -.3));
    EXPECT_EQ(h(1, 0), Complex(1, .3));
    EXPECT_DOUBLE_EQ(h(0, 0).real(), .6);
}

TEST_F(RTPropagator, FockMatchesDenseForCachedSymmetricPairs)
{
    for (int i = 0; i < 2; ++i)
    {
        for (int k = 0; k < 2; ++k)
            eri(i, 1 - i, k, 1 - k) = .25;
    }
    internal::IntegralWorkspace ints;
    ints.n_basis = 2;
    ints.ERI = eri;
    internal::ExactJK cache;
    cache.prepare(ints.view());
    const xt::xtensor<double, 4> empty;
    internal::RTPropagator cached(det, core, empty, &cache);
    density[0](0, 1) = Complex(.5, .25);
    density[0](1, 0) = std::conj(density[0](0, 1));
    rt.fock(density);
    cached.fock(density);
    EXPECT_EQ(cached.hamiltonian(0), h);
}

TEST_F(RTPropagator, RequireMemoryRejectsUnbudgetedPairRows)
{
    internal::IntegralWorkspace ints;
    ints.n_basis = 2;
    ints.ERI = eri;
    internal::ExactJK cache;
    cache.prepare(ints.view());
    const double budget = (cache.cache_bytes() + 4 * sizeof(const double*) + 3 * sizeof(ATV::scf::RTSample) +
                           std::size_t{27} * 4 * sizeof(Complex) + std::size_t{3} * 4 * sizeof(double) - 1) /
                          1e6;
    EXPECT_THROW(internal::RTPropagator::require_memory(2, {1, 1}, 0., &cache, budget, false, false),
                 std::length_error);
}

TEST(RTOrbitals, ActionMatchesHermitianEigenmodes)
{
    // σ_y has eigenvalues ±1 and eigenvectors (1,±i)/sqrt(2).
    internal::RTOrbitals alpha({{1., 0.}, {0., 1.}}, 1, 2.);
    const RTMatrix h = {{0., Complex(0, -1)}, {Complex(0, 1), 0.}};
    RTMatrix q = xt::zeros<Complex>({2, 1});
    q(0, 0) = 1.;
    alpha.action(h, 2.3, q);
    EXPECT_LT(std::abs(q(0, 0) - std::cos(2.3)), 1e-14);
    EXPECT_LT(std::abs(q(1, 0) - std::sin(2.3)), 1e-14);
}

TEST(RTOrbitals, ActionRejectsMismatchedOccupiedBlock)
{
    internal::RTOrbitals alpha({{1., 0.}, {0., 1.}}, 1, 2.);
    RTMatrix full = xt::zeros<Complex>({2, 2});
    EXPECT_THROW(alpha.action(full, 1., full), std::invalid_argument);
}

TEST_F(RTPropagator, FockRejectsMissingSpin)
{
    internal::RTPropagator pair(uhf, core, eri);
    EXPECT_THROW(pair.fock(density), std::invalid_argument);
}

TEST_F(RTPropagator, ImpulseUpdatesDensity)
{
    // exp(-i π σ_x/4)|0> = (1,-i)/sqrt(2).
    rt.impulse({core, core, core}, {.1, 1, {std::numbers::pi / 4, 0., 0.}, false, 1});
    EXPECT_LT(std::abs(rt.density(0)(0, 1) - Complex(0., 1.)), 1e-14);
}

TEST_F(RTPropagator, AdvanceFrozenUpdatesDensity)
{
    // With an orbital gap of one, a quarter period adds a phase of -i.
    rt.impulse({core, core, core}, {std::numbers::pi / 2, 1, {std::numbers::pi / 4, 0., 0.}, true, 1});
    rt.advance_frozen();
    EXPECT_LT(std::abs(rt.density(0)(0, 1) + 1.), 1e-14);
}

TEST_F(RTPropagator, MidpointRebuildsAtHalfStep)
{
    // Initially unoccupied orbital contributes g |Q_1|² only at midpoint.
    eri(1, 1, 1, 1) = 2;
    rt.midpoint(.4);
    EXPECT_NEAR(h(1, 1).real(), 2 * std::pow(std::sin(.2), 2), 1e-14);
    EXPECT_NEAR(rt.density(0)(0, 0).real() + rt.density(0)(1, 1).real(), 2., 1e-14);
}
TEST_F(RTPropagator, SampleSubtractsElectronicMoment)
{
    internal::RTPosition position{core, core, core};
    for (auto& r : position)
        r.fill(0.);
    position[2](0, 0) = .75;
    ATV::scf::RTSample s;
    xt::xtensor<double, 2> overlap = {{1., 0.}, {0., 1.}};
    rt.sample(s, overlap, position, {0, 0, 1});
    EXPECT_EQ(s.dipole[2], -.5);
    EXPECT_EQ(s.electrons, 2.);
}

TEST_F(RTPropagator, FockSharesCoulombAndKeepsSeparateComplexExchange)
{
    // With only (00|11) and its transpose, J_00 = g(Pa_11 + Pb_11)
    // and K_01 = g P_01 for each spin separately.
    eri(0, 0, 1, 1) = eri(1, 1, 0, 0) = .5;
    internal::RTPropagator pair(uhf, core, eri);
    std::array<RTMatrix, 2> inputs;
    inputs[0] = {{.5, Complex(0., .5)}, {Complex(0., -.5), .5}};
    inputs[1] = {{.75, Complex(.25, -.25)}, {Complex(.25, .25), .25}};
    pair.fock(inputs);
    const auto& a = pair.hamiltonian(0);
    const auto& b = pair.hamiltonian(1);
    EXPECT_EQ(a(0, 0), Complex(.375, 0.));
    EXPECT_EQ(b(0, 0), a(0, 0));
    EXPECT_EQ(a(0, 1), Complex(1., -.25));
    EXPECT_EQ(b(0, 1), Complex(.875, .125));
    EXPECT_EQ(b(1, 0), std::conj(b(0, 1)));

    internal::IntegralWorkspace ints;
    ints.n_basis = 2;
    ints.ERI = eri;
    internal::ExactJK cache;
    cache.prepare(ints.view());
    internal::RTPropagator cached(uhf, core, {}, &cache);
    cached.fock(inputs);
    EXPECT_EQ(cached.hamiltonian(0), a);
    EXPECT_EQ(cached.hamiltonian(1), b);
}

TEST_F(RTPropagator, MidpointUsesBothHalfTimeDensities)
{
    // Self exchange cancels each spin's own (11|11) Coulomb term.
    // Starting in |0>, both see σ_x, so the other spin contributes
    // g sin²(dt/2) to the midpoint. The full step starts at |0>.
    eri(1, 1, 1, 1) = 2.;
    internal::RTPropagator pair(uhf, core, eri);
    pair.midpoint(.4);
    const double shift = 2 * std::pow(std::sin(.2), 2);
    const double frequency = std::hypot(1., shift / 2);
    for (std::size_t spin = 0; spin < 2; ++spin)
    {
        EXPECT_NEAR(pair.hamiltonian(spin)(1, 1).real(), shift, 1e-14);
        EXPECT_NEAR(pair.density(spin)(1, 1).real(), std::pow(std::sin(.4 * frequency) / frequency, 2), 1e-14);
    }
}

TEST_F(RTPropagator, RequireMemoryIncludesSecondChannel)
{
    // 2 AOs, three snapshots. 2500 bytes fits one workspace only.
    EXPECT_NO_THROW(internal::RTPropagator::require_memory(2, {1, 1}, 0., nullptr, .0025, false, true));
    EXPECT_THROW(internal::RTPropagator::require_memory(2, {1, 1}, 0., nullptr, .0025, true, true), std::length_error);
}
} // namespace
