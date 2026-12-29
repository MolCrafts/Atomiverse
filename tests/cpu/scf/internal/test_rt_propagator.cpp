#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/rt_propagator.h"
#include <gtest/gtest.h>
namespace
{
using namespace ATV::cpu::scf;
using Complex = std::complex<double>;
struct RTPropagator : testing::Test
{
    RealMatrix c = {{1., 0.}, {0., 1.}};
    xt::xtensor<double, 2> core = {{0., 1.}, {1., 0.}};
    xt::xtensor<double, 4> eri = xt::zeros<double>({2, 2, 2, 2});
    internal::RTPropagator rt{c, 1, core, eri};
};

TEST_F(RTPropagator, FockRetainsImaginaryExchange)
{
    eri(0, 0, 1, 1) = eri(1, 1, 0, 0) = .6;
    rt.p(0, 0) = rt.p(1, 1) = 1.;
    rt.p(0, 1) = Complex(0, 1);
    rt.p(1, 0) = Complex(0, -1);
    rt.fock();
    EXPECT_EQ(rt.h(0, 1), Complex(1, -.3));
    EXPECT_EQ(rt.h(1, 0), Complex(1, .3));
    EXPECT_DOUBLE_EQ(rt.h(0, 0).real(), .6);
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
    internal::RTPropagator cached(c, 1, core, empty, &cache);
    rt.p(0, 1) = Complex(.5, .25);
    rt.p(1, 0) = std::conj(rt.p(0, 1));
    cached.p = rt.p;
    rt.fock();
    cached.fock();
    EXPECT_EQ(cached.h, rt.h);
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
    EXPECT_THROW(internal::RTPropagator::require_memory(2, {1, 1}, 0., &cache, budget), std::length_error);
}

TEST_F(RTPropagator, ActionMatchesHermitianEigenmodes)
{
    // σ_y has eigenvalues ±1 and eigenvectors (1,±i)/sqrt(2).
    rt.h.fill(0.);
    rt.h(0, 1) = Complex(0, -1);
    rt.h(1, 0) = Complex(0, 1);
    rt.action(rt.h, 2.3, rt.q);
    EXPECT_LT(std::abs(rt.q(0, 0) - std::cos(2.3)), 1e-14);
    EXPECT_LT(std::abs(rt.q(1, 0) - std::sin(2.3)), 1e-14);
}
TEST_F(RTPropagator, MidpointRebuildsAtHalfStep)
{
    // Initially unoccupied orbital contributes g |Q_1|² only at midpoint.
    eri(1, 1, 1, 1) = 2;
    rt.midpoint(.4);
    EXPECT_NEAR(rt.h(1, 1).real(), 2 * std::pow(std::sin(.2), 2), 1e-14);
    EXPECT_NEAR(rt.p(0, 0).real() + rt.p(1, 1).real(), 2., 1e-14);
}
TEST_F(RTPropagator, SampleSubtractsElectronicMoment)
{
    for (auto& r : rt.position)
        r.fill(0.);
    rt.position[2](0, 0) = .75;
    ATV::scf::RTSample s;
    xt::xtensor<double, 2> overlap = {{1., 0.}, {0., 1.}};
    rt.sample(s, overlap, {0, 0, 1});
    EXPECT_EQ(s.dipole[2], -.5);
    EXPECT_EQ(s.electrons, 2.);
}
} // namespace
