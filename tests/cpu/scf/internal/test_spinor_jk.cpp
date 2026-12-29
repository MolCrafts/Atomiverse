#include "atomiverse/cpu/scf/internal/spinor_jk.h"

#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <limits>

#include "atomiverse/cpu/scf/internal/integrals.h"
#include "support/reference.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
namespace spin = ATV::cpu::scf::internal;

cpu::Frame hcl()
{
    cpu::Frame frame{2};
    frame.span(kAtom_atomic_number)[0] = 17;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_z)[1] = 1.275;
    return frame;
}

TEST(SpinorJK, StepMatchesDirectComplexBlocksAndIncrements)
{
    // PySCF 2.15.1 GHF.get_jk(hermi=1), max_memory=0, direct_scf_tol=1e-13,
    // HCl 1.275 Å, Cartesian 6-31G*. For zero-based i,j and t=1,2 take the
    // Hermitian part of ((7i+11j+tij+3t)%29-14 + i_unit*((13i+5j+2tij+t)%31-15))/128
    // in individually normalized AOs. Stored J,K and 0.5 Tr(P(J-K)) use the same basis.
    spin::IntegralWorkspace pack(hcl(), BasisSet::Pople631Gs);
    ASSERT_EQ(pack.n_basis, 21);
    ASSERT_EQ(pack.ERI.size(), 0u);
    spin::SpinorJK jk(pack.view());
    EXPECT_FALSE(jk.engine().cached());
    EXPECT_EQ(jk.engine().cache_bytes(), 0u);
    constexpr std::size_t budget = 64 * 1024;
    spin::SpinorJK retained(pack.view(), budget);
    EXPECT_FALSE(retained.engine().cached());
    EXPECT_GT(retained.engine().cache_bytes(), 0u);
    EXPECT_LE(retained.engine().cache_bytes(), budget);
    atv_test::Reference pin("ghf_direct_spinor");
    const int n = pack.n_basis;
    RealMatrix pr;
    RealMatrix pi;
    RealMatrix jr;
    RealMatrix ji;
    RealMatrix kr;
    RealMatrix ki;
    double energy = 0.;
    auto density = spin::zeros(2 * n, 2 * n);
    const auto weight = [&](int i, int j) { return 1. / std::sqrt(pack.S(i % n, i % n) * pack.S(j % n, j % n)); };
    const auto check = [&](spin::SpinorJK& engine) {
        engine.step(density);
        const auto& coulomb = engine.coulomb();
        const auto& exchange = engine.exchange();
        for (int i = 0; i < 2 * n; ++i)
        {
            for (int j = 0; j < 2 * n; ++j)
            {
                const auto w = weight(i, j);
                ASSERT_LE(std::abs(w * coulomb(i, j) - std::complex<double>(jr(i, j), ji(i, j))), 1e-9)
                    << i << "," << j;
                ASSERT_LE(std::abs(w * exchange(i, j) - std::complex<double>(kr(i, j), ki(i, j))), 1e-9)
                    << i << "," << j;
            }
        }
        EXPECT_NEAR(0.5 * (spin::real_trace_ji(coulomb, density) - spin::real_trace_ji(exchange, density)), energy,
                    1e-8);
    };
    for (int t = 1; t <= 2; ++t)
    {
        pin(pr, pi, jr, ji, kr, ki, energy);
        for (int i = 0; i < 2 * n; ++i)
        {
            for (int j = 0; j < 2 * n; ++j)
                density(i, j) = weight(i, j) * std::complex<double>(pr(i, j), pi(i, j));
        }
        check(jk);
        check(retained);
    }
    spin::SpinorJK fresh(pack.view());
    check(fresh);
}

TEST(SpinorJK, StepRejectsInvalidDensities)
{
    spin::IntegralWorkspace pack(hcl(), BasisSet::Pople631Gs);
    spin::SpinorJK jk(pack.view());
    const int m = 2 * pack.n_basis;
    EXPECT_THROW(jk.step(spin::zeros(m, m - 1)), std::invalid_argument);
    EXPECT_THROW(jk.step(spin::zeros(m / 2, m / 2)), std::invalid_argument);
    auto p = spin::zeros(m, m);
    p(0, m - 1) = 1.;
    EXPECT_THROW(jk.step(p), std::invalid_argument);
    p(m - 1, 0) = 1.;
    p(0, 0) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(jk.step(p), std::invalid_argument);
}

TEST(SpinorJK, ConstructorRequiresShellsWithoutStoredIntegrals)
{
    spin::IntegralWorkspace empty;
    EXPECT_THROW(spin::SpinorJK{empty.view()}, std::invalid_argument);
    spin::IntegralWorkspace dense(hcl(), BasisSet::Pople631Gs, 0, true);
    EXPECT_THROW(spin::SpinorJK{dense.view()}, std::invalid_argument);
}
} // namespace
