#include "atomiverse/cpu/scf/internal/charged_davidson.h"
#include "atomiverse/cpu/scf/internal/ueom_ip.h"
#include "test_ueom_ip_helpers.h"
#include <gtest/gtest.h>
#include <numeric>

namespace ATV::cpu::scf::internal
{
namespace
{
using Operator = UeomIp;
using Spin = Operator::Spin;
using Vector = Operator::Vector;

class UeomIp : public testing::Test
{
  protected:
    [[nodiscard]] const CCSDSolution& solution() const { return s; }

  private:
    // Noninteracting determinant with two alpha holes and one beta hole.
    CCSDSolution s;
    void SetUp() override
    {
        s.no = s.nv = 3;
        s.n_alpha = s.n_vir_b = 2;
        s.n_beta = s.n_vir_a = 1;
        s.foo = {{-3., 0., 0.}, {0., -2., 0.}, {0., 0., -1.}};
        s.fvv = {{4., 0., 0.}, {0., 5., 0.}, {0., 0., 6.}};
        s.t1 = s.fov = xt::zeros<double>({3, 3});
        s.t2 = s.oooo = s.ooov = s.ovov = s.oovv = s.ovvv = xt::zeros<double>({3, 3, 3, 3});
    }
};

TEST_F(UeomIp, ApplyReproducesVerticalRemovalEigenpairs)
{
    for (const auto& p : ueom_ip::parents())
    {
        SCOPED_TRACE(p.name);
        const ueom_ip::ReferenceState state(p);
        const auto& ground = state.cycle.solution;
        const EomImds im(ground, EomImds::Sector::Ionization);
        Operator alpha(im, ground.n_alpha, ground.n_vir_a, Spin::Alpha);
        Operator beta(im, ground.n_alpha, ground.n_vir_a, Spin::Beta);
        ASSERT_EQ(p.input.right.size(), p.roots_ev.size());
        for (std::size_t k = 0; k < p.roots_ev.size(); ++k)
        {
            SCOPED_TRACE(k);
            // A single action on a normalized right eigenvector gives
            // omega = r^T J r and the full residual J r - omega r.
            const auto& r = p.input.right[k];
            auto image = (k == p.beta_root ? beta : alpha).apply(r);
            const double omega = std::inner_product(r.begin(), r.end(), image.begin(), 0.);
            EXPECT_NEAR(omega * units::kHartreeInEv, p.roots_ev[k], 1e-5);
            subtract_scaled(image, omega, r);
            EXPECT_LT(std::sqrt(std::inner_product(image.begin(), image.end(), image.begin(), 0.)), 1e-9);
        }
    }
}

TEST_F(UeomIp, ApplyCountsBothHoleEnergiesOnce)
{
    const EomImds im(solution(), EomImds::Sector::Ionization);
    Operator alpha(im, 2, 1, Spin::Alpha);
    Operator beta(im, 2, 1, Spin::Beta);
    // -eps_i and eps_a-eps_i-eps_j. Mixed pairs have the particle fastest.
    EXPECT_EQ(alpha.apply({1, 1, 1, 1, 1, 1, 1}), (Vector{3, 2, 9, 9, 10, 8, 9}));
    EXPECT_EQ(beta.apply({1, 1, 1}), (Vector{1, 8, 7}));
}

TEST_F(UeomIp, ApplyReversesTheMixedPairInExchange)
{
    EomImds im(solution(), EomImds::Sector::Ionization);
    // For sigma_10^0 with j=0, W_2011 r_20^1 = -W_2011 r_02^1.
    im.Wovvo(2, 0, 1, 1) = 7;
    im.Fov(2, 1) = 3;
    Operator alpha(im, 2, 1, Spin::Alpha);
    EXPECT_EQ(alpha.apply({0, 0, 0, 1, 0, 0, 0}), (Vector{-3, 0, -7, 9, 0, 0, 0}));
    EXPECT_EQ(alpha.apply(Vector(7)), Vector(7));
}

TEST_F(UeomIp, ApplyAntisymmetrizesEqualSpinHoles)
{
    EomImds im(solution(), EomImds::Sector::Ionization);
    im.Fov(1, 0) = 2;
    im.Fov(0, 0) = 3;
    im.Wooov(1, 0, 0, 0) = 5;
    im.Wovoo(0, 0, 1, 0) = 11;
    Operator alpha(im, 2, 1, Spin::Alpha);
    EXPECT_EQ(alpha.apply({1, 0, 1, 0, 0, 0, 0}), (Vector{10, -3, 20, 0, 0, 0, 0}));
}

TEST_F(UeomIp, DiagonalIncludesPairExchangeAndThreeBodyTerm)
{
    EomImds im(solution(), EomImds::Sector::Ionization);
    im.Woooo(2, 0, 2, 0) = 2;
    im.Wovvo(2, 0, 0, 2) = 3;
    im.Wovvo(0, 0, 0, 0) = 5;
    im.Woovv(2, 0, 1, 0) = 7;
    im.t2(2, 0, 0, 1) = 11;
    Operator beta(im, 2, 1, Spin::Beta);
    // 8 + 2 + 3 + 5 + 7*11. The other pair shares only the beta spectator.
    EXPECT_EQ(beta.diagonal(), (Vector{1, 95, 10}));
    EXPECT_EQ(beta.apply({0, 1, 0}), (Vector{0, 95, 0}));
}

TEST_F(UeomIp, ApplyRejectsWrongDimension)
{
    const EomImds im(solution(), EomImds::Sector::Ionization);
    Operator beta(im, 2, 1, Spin::Beta);
    EXPECT_THROW(static_cast<void>(beta.apply({1, 2})), std::invalid_argument);
}

TEST_F(UeomIp, ConstructorRejectsEmptyRemovalSector)
{
    const EomImds im(solution(), EomImds::Sector::Ionization);
    EXPECT_THROW(Operator(im, 3, 1, Spin::Beta), std::invalid_argument);
}

TEST_F(UeomIp, CheckCountRejectsAbsentVirtualSpace)
{
    CCSDSolution empty;
    empty.no = empty.n_alpha = 1;
    EXPECT_THROW(Operator::check_count(empty, 1), std::invalid_argument);
}
} // namespace
} // namespace ATV::cpu::scf::internal
