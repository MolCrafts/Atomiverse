#include "atomiverse/cpu/scf/internal/df_uccsd.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::scf;

TEST(DfUccsd, LaddersContractUnequalVirtualSpacesAndSameSpinExchange)
{
    CCSDSolution s;
    s.no = 3;
    s.nv = 5;
    s.n_alpha = 2;
    s.n_beta = 1;
    s.n_vir_a = 2;
    s.n_vir_b = 3;
    // One auxiliary. B_alpha = [[2,1],[1,3]], B_beta = diag(4,5,6).
    const RealMatrix a = {{0., 0., 0., 0., 0., 2., 0., 0., 1., 3.}};
    const RealMatrix b = {{0., 0., 4., 0., 0., 5., 0., 0., 0., 6.}};
    s.oooo = xt::zeros<double>({3, 3, 3, 3});
    s.ooov = xt::zeros<double>({3, 3, 3, 5});
    s.oovv = xt::zeros<double>({3, 3, 5, 5});
    s.ovvv = xt::zeros<double>({3, 5, 5, 5});
    s.t1 = xt::zeros<double>({3, 5});
    internal::DfUccsd work({a, b}, s);
    internal::DfUccsd::Tensor tau = xt::zeros<double>({3, 3, 5, 5});
    auto out = tau;
    tau(0, 2, 0, 4) = 2.;
    tau(1, 0, 1, 0) = 1.;
    tau(1, 0, 0, 1) = -1.;
    work.ladders(s, tau, out);
    // B_alpha tau B_beta^T and det(B_alpha) times the antisymmetric unit.
    EXPECT_DOUBLE_EQ(out(0, 2, 0, 4), 24.);
    EXPECT_DOUBLE_EQ(out(1, 0, 1, 0), 5.);

    s.oooo(0, 2, 0, 2) = 3.;
    s.oovv(0, 2, 0, 4) = 2.;
    s.oovv(1, 0, 1, 0) = 3.;
    s.oovv(1, 0, 0, 1) = -3.;
    work.ladders(s, tau, out);
    // Add (3 + 2*2)*2 for mixed spins and (3 + 3)/2 for equal spins.
    EXPECT_DOUBLE_EQ(out(0, 2, 0, 4), 38.);
    EXPECT_DOUBLE_EQ(out(0, 2, 1, 4), 12.);
    EXPECT_DOUBLE_EQ(out(0, 2, 1, 3), 0.);
    EXPECT_DOUBLE_EQ(out(1, 0, 1, 0), 8.);
}
} // namespace
