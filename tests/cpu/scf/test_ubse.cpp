#include "atomiverse/cpu/scf/bse.h"
#include "atomiverse/cpu/scf/internal/ubse.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "ubse_reference.h"

#include <gtest/gtest.h>

namespace ATV::cpu::scf
{
TEST(UBSE, SolveRequiresConvergedUhf)
{
    const UHF mf(BasisSet::STO3G, 3, 2, 1);
    EXPECT_THROW((void)BSE<UHF>{mf}.solve(1), std::runtime_error);
}

TEST(UBSE, SolveRejectsApproximateCoulombBeforeReference)
{
    UHF mf(BasisSet::STO3G, 3, 2, 1);
    const BSE<UHF> solver(mf);
    for (auto kind : {Coulomb::RI, Coulomb::CFMM})
    {
        mf.set_coulomb(kind);
        EXPECT_THROW((void)solver.solve(1), std::invalid_argument);
    }
}

TEST(StaticScreening, ScreenIncludesBothSpins)
{
    // PySCF 2.15.1, H4+ input in ubse_reference.h. Frobenius norms
    // of the two screened OV diagonal blocks from _get_lpq_bar_by_block.
    const auto gw = internal::four_hydrogen_gw();
    const auto& qp = gw.qp;
    const RealVector gaps = {qp(0, 2) - qp(0, 0), qp(0, 3) - qp(0, 0), qp(0, 2) - qp(0, 1), qp(0, 3) - qp(0, 1),
                             qp(1, 1) - qp(1, 0), qp(1, 2) - qp(1, 0), qp(1, 3) - qp(1, 0)};
    const internal::StaticScreening dielectric(gw.ov, gaps);
    RealMatrix bar = gw.ov;
    dielectric.screen(bar);
    const RealMatrix w = xt::linalg::dot(xt::transpose(gw.ov), bar);
    EXPECT_NEAR(xt::linalg::norm(xt::view(w, xt::range(0, 4), xt::range(0, 4))), 0.18077094167559202, 1e-9);
    EXPECT_NEAR(xt::linalg::norm(xt::view(w, xt::range(4, 7), xt::range(4, 7))), 0.11514546635141956, 1e-9);
}

TEST(StaticScreening, ConstructorRejectsNonpositiveGap)
{
    const RealMatrix ov = {{1.}};
    EXPECT_THROW((void)internal::StaticScreening(ov, {0.}), std::runtime_error);
}
} // namespace ATV::cpu::scf
