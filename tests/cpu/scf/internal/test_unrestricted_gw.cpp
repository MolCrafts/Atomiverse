#include "atomiverse/cpu/scf/internal/unrestricted_gw.h"

#include <gtest/gtest.h>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xadapt.hpp>

#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "support/reference.h"

namespace ATV::cpu::scf::internal
{
TEST(UnrestrictedGW, BroadenedQuasiparticleFollowsLocalRoot)
{
    // Single pole at zero. For center = 0.01 Ha, w = 0.02 Ha
    // solves w - center = g*w/(w^2 + (3*0.005)^2) with g = 0.0003125 Ha^2.
    const RealMatrix poles = {{0.}};
    const RealMatrix weights = {{0.0003125}};
    EXPECT_NEAR(broadened_quasiparticle(0.01, poles, weights), 0.02, 1e-12);
}

TEST(UnrestrictedGW, BroadenedQuasiparticleRejectsMismatchedWeights)
{
    const RealMatrix poles = {{0., 1.}};
    const RealMatrix weights = {{0.1}};
    EXPECT_THROW((void)broadened_quasiparticle(0., poles, weights), std::invalid_argument);
}

TEST(UnrestrictedGW, UnrestrictedGwCouplesBothSpinBlocks)
{
    // PySCF 2.15.1, STO-3G H4+ doublet, MINAO, UHF energy and gradient 1e-11.
    // Coordinates below in Angstrom multiplied by 1.8897261245650618 for Bohr.
    // File contains mo_coeff and mo_energy per spin, in the original order.
    // UGWExactDF, def2-universal-jkfit, vhf_df=False, eta=0.005, nonlinear.
    Frame frame(4);
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = 3. * (i / 2);
        frame.span(kAtom_y)[i] = 0.;
        frame.span(kAtom_z)[i] = (i % 2) * (i < 2 ? 1.10 : 0.74);
    }
    frame.box = Box::cubic(20.);
    const IntegralWorkspace ints(frame, BasisSet::STO3G, 1, false, "", {}, false, true);
    RealMatrix ca, cb;
    std::vector<double> ea, eb;
    atv_test::Reference pin("ubse_h4");
    pin(ca, ea, cb, eb);
    const SlaterDeterminant det(ca, xt::adapt(ea), {1., 1., 0., 0.}, 2, cb, xt::adapt(eb), {1., 0., 0., 0.}, 1);
    const auto gw = unrestricted_gw(det, ints.view());
    // Frobenius norm of the concatenated L_ov Gram matrix, and gw.mo_energy.
    const RealMatrix gram = xt::linalg::dot(xt::transpose(gw.ov), gw.ov);
    EXPECT_NEAR(xt::linalg::norm(gram), 0.4150518758660538, 1e-9);
    EXPECT_NEAR(gw.qp(0, 1), -0.7664830781640215, 1e-7);
    EXPECT_NEAR(gw.qp(1, 1), -0.4778558507659771, 1e-7);
}
} // namespace ATV::cpu::scf::internal
