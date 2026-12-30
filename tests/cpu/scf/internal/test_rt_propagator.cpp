#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/rt_dipoles.h"
#include "atomiverse/cpu/scf/internal/rt_propagator.h"
#include "cpu/scf/mean_field_helpers.h"
#include "support/reference.h"
#include <gtest/gtest.h>
#include <numbers>
#include <xtensor/containers/xadapt.hpp>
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

// PySCF 2.15.1, Cartesian STO-3G UHF, MINAO without spin breaking, DIIS(8,1),
// conv_tol=1e-11, conv_tol_grad=1e-12/sqrt(2). O2 along z at 1.2075 Å,
// then O(0,0,.1173), H(0,±.7572,-.4692) Å, coordinates ×1.8897261245650618.
// Keep the stationary orbitals and AO operators fixed so no SCF solve enters the test.
struct ImpulseInput
{
    RealMatrix ca, cb;
    std::vector<double> ea, eb, fa, fb;
    xt::xtensor<double, 2> overlap, hcore, pairs;
    internal::RTPosition position;
    std::array<double, 3> nuclear{};
    double repulsion{};

    void read(atv_test::Reference& in)
    {
        in(ca, ea, fa, cb, eb, fb, overlap, hcore, position, pairs, nuclear, repulsion);
    }
};

TEST_F(RTPropagator, SampleMatchesUnrestrictedImpulse)
{
    // kernel() energies, nuclear moment minus Tr(r P) and Tr(S P_spin) at 0-, 0+
    // and each step. Frozen orbital phases then exponential midpoint via UHF.get_jk
    // (hermi=1) and get_fock(cycle=-1) at the initial and predicted half steps.
    const auto inputs = atv_test::Reference::load<std::array<ImpulseInput, 2>>("rt_td_uhf_inputs");
    using Trace = std::array<std::array<double, 5>, 22>;
    const auto pins = atv_test::Reference::load<std::array<Trace, 4>>("rt_td_uhf");
    constexpr std::array energies{-147.63394678545026, -74.65589871362083};
    for (std::size_t i = 0; i < inputs.size(); ++i)
    {
        SCOPED_TRACE(i);
        const auto& in = inputs[i];
        const std::array counts = i == 0 ? std::array{9, 7} : std::array{5, 4};
        const SlaterDeterminant ground(in.ca, xt::adapt(in.ea), xt::adapt(in.fa), counts[0], in.cb, xt::adapt(in.eb),
                                       xt::adapt(in.fb), counts[1]);
        const auto n = in.ca.shape()[0];
        const xt::xtensor<double, 4> integrals = xt::reshape_view(in.pairs, {n, n, n, n});
        internal::RTPropagator stationary(ground, in.hcore, integrals);
        stationary.fock(std::array{stationary.density(0), stationary.density(1)});
        double energy = in.repulsion + .5 * ground.expect(in.hcore);
        for (std::size_t spin = 0; spin < counts.size(); ++spin)
        {
            for (int j = 0; j < counts[spin]; ++j)
                energy += .5 * stationary.hamiltonian(spin)(j, j).real();
        }
        EXPECT_NEAR(energy, energies[i], 1e-11);
        const RTMatrix initial = stationary.density(0) + stationary.density(1);
        stationary.impulse(in.position, {.02, 50, {}, false, 1});
        for (int step = 0; step < 50; ++step)
        {
            stationary.midpoint(.02);
            EXPECT_LE(xt::amax(xt::abs(stationary.density(0) + stationary.density(1) - initial))(), 1e-9);
        }

        std::array<std::array<double, 3>, 22> fixed{};
        double difference = 0.;
        for (bool frozen : {true, false})
        {
            internal::RTPropagator response(ground, in.hcore, integrals);
            const auto& pin = pins[2 * i + (frozen ? 0 : 1)];
            for (std::size_t k = 0; k < pin.size(); ++k)
            {
                SCOPED_TRACE(k);
                if (k == 1)
                {
                    response.impulse(in.position, {.02, 20, {.003, -.002, .004}, frozen, 6});
                }
                else if (k > 1 && frozen)
                {
                    response.advance_frozen();
                }
                else if (k > 1)
                {
                    response.midpoint(.02);
                }
                ATV::scf::RTSample sample;
                response.sample(sample, in.overlap, in.position, in.nuclear);
                ASSERT_TRUE(sample.spin_electrons);
                for (std::size_t spin = 0; spin < counts.size(); ++spin)
                {
                    EXPECT_NEAR((*sample.spin_electrons)[spin], pin[k][3 + spin], 1e-9);
                    EXPECT_NEAR((*sample.spin_electrons)[spin], counts[spin], 1e-9);
                }
                EXPECT_LE(sample.hermiticity, 1e-11);
                EXPECT_LE(sample.idempotency, 1e-9);
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    EXPECT_NEAR(sample.dipole[axis], pin[k][axis], 1e-6);
                    if (frozen)
                    {
                        fixed[k][axis] = sample.dipole[axis];
                    }
                    else if (k > 1)
                    {
                        difference = std::max(difference, std::abs(sample.dipole[axis] - fixed[k][axis]));
                    }
                }
            }
        }
        EXPECT_GT(difference, 1e-4);
    }
}

TEST_F(RTPropagator, MidpointMatchesRestrictedLimitInNormalizedBasis)
{
    // H2 has bonding and antibonding orbitals fixed by parity. UHF normalizes
    // the rounded STO-3G contractions, so P' = diag(norm) P diag(norm).
    const auto frame = atv_test::scf::make_h2_frame();
    const internal::IntegralWorkspace r(frame, BasisSet::STO3G, 0, true);
    const internal::IntegralWorkspace u(frame, BasisSet::STO3G, 0, true, {}, {}, false, true);
    const auto orbitals = [](const auto& s) {
        const double g = 1 / std::sqrt(2 * (s(0, 0) + s(0, 1)));
        const double a = 1 / std::sqrt(2 * (s(0, 0) - s(0, 1)));
        return RealMatrix{{g, a}, {g, -a}};
    };
    const auto cu = orbitals(u.S);
    const SlaterDeterminant closed(orbitals(r.S), {0., 1.}, {1., 0.}, 1);
    const SlaterDeterminant split(cu, {0., 1.}, {1., 0.}, 1, cu, {0., 1.}, {1., 0.}, 1);
    internal::RTPropagator restricted(closed, r.Hcore, r.ERI);
    internal::RTPropagator unrestricted(split, u.Hcore, u.ERI);
    const internal::RTDipoles dr(r.atoms, r.shells, r.c2s);
    const internal::RTDipoles du(u.atoms, u.shells, u.c2s);
    const ATV::scf::internal::RTImpulse field(.02, 10, {.003, -.002, .004}, false, 1);
    for (int step = -1; step <= 10; ++step)
    {
        if (step == 0)
        {
            restricted.impulse(dr.position, field);
            unrestricted.impulse(du.position, field);
        }
        else if (step > 0)
        {
            restricted.midpoint(field.dt);
            unrestricted.midpoint(field.dt);
        }
        ATV::scf::RTSample rs;
        ATV::scf::RTSample us;
        rs.density.resize(4);
        us.density.resize(4);
        restricted.sample(rs, r.S, dr.position, dr.nuclear);
        unrestricted.sample(us, u.S, du.position, du.nuclear);
        EXPECT_FALSE(rs.spin_electrons);
        for (int j = 0; j < 4; ++j)
        {
            const double scale = std::sqrt(r.S(j % 2, j % 2) * r.S(j / 2, j / 2));
            EXPECT_LE(std::abs(us.density[j] - scale * rs.density[j]), 1e-10);
        }
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_NEAR(us.dipole[axis], rs.dipole[axis], 1e-10);
    }
}
} // namespace
