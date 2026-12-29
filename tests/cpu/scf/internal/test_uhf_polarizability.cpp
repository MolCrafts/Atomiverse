#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/uhf_polarizability.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::scf;
using internal::UhfPolarizability;

const RealMatrix c = {{1., 0.}, {0., 1.}};
const RealVector eps = {0., 2.};
const RealVector occ = {1., 0.};

void prepare_model(internal::IntegralWorkspace& ints, internal::ExactJK& jk)
{
    // Orthonormal two-orbital model. (00|00)=0.6, (11|00)=0.4,
    // (10|10)=0.1, with all chemist's permutations.
    ints.n_basis = 2;
    ints.Hcore = {{0., 0.}, {0., 2.}};
    ints.ERI = xt::zeros<double>({2, 2, 2, 2});
    ints.ERI(0, 0, 0, 0) = 0.6;
    ints.ERI(1, 1, 0, 0) = ints.ERI(0, 0, 1, 1) = 0.4;
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
            ints.ERI(i, 1 - i, j, 1 - j) = 0.1;
    }
    jk.prepare(ints.view());
}

TEST(UhfPolarizability, ApplyCouplesSpinsOnlyByCoulomb)
{
    internal::IntegralWorkspace ints;
    internal::ExactJK jk;
    prepare_model(ints, jk);
    const SlaterDeterminant det(c, eps, occ, 1, c, eps, occ, 1);
    const UhfPolarizability response(det, ints.view(), jk);
    // Helgaker, Jørgensen and Olsen, ch. 10. Physical gap = 2 + 2(0.4) - 0.1 - 0.6.
    // Same-spin shift 2(10|10)-(11|00)-(10|01)=-0.3, opposite spin 2(10|10)=0.2.
    const auto y = response.apply({1., 0., 0., 1.});
    ASSERT_EQ(y.size(), 4U);
    EXPECT_NEAR(y(0), 1.8, 1e-14);
    EXPECT_NEAR(y(1), 0.2, 1e-14);
    EXPECT_NEAR(y(2), 0.2, 1e-14);
    EXPECT_NEAR(y(3), 1.8, 1e-14);
}

TEST(UhfPolarizability, ApplyCancelsOneElectronSelfInteraction)
{
    internal::IntegralWorkspace ints;
    internal::ExactJK jk;
    prepare_model(ints, jk);
    const SlaterDeterminant det(c, eps, occ, 1, c, eps, {0., 0.}, 0);
    const UhfPolarizability response(det, ints.view(), jk);
    // With no beta electrons, the J-K gap shift cancels the induced term exactly.
    EXPECT_NEAR(response.apply({1.})(0), 2., 1e-14);
}

TEST(UhfPolarizability, ConstructorRejectsInvalidReferences)
{
    internal::IntegralWorkspace ints;
    internal::ExactJK jk;
    prepare_model(ints, jk);
    const SlaterDeterminant restricted(c, eps, occ, 1);
    const SlaterDeterminant fractional(c, eps, {0.5, 0.5}, 1, c, eps, occ, 1);
    const SlaterDeterminant full(c, eps, {1., 1.}, 2, c, eps, {1., 1.}, 2);
    for (const auto* det : {&restricted, &fractional, &full})
        EXPECT_THROW((UhfPolarizability{*det, ints.view(), jk}), std::invalid_argument);
    ints.Hcore(1, 1) = -1.;
    const SlaterDeterminant inverted(c, eps, occ, 1, c, eps, occ, 1);
    EXPECT_THROW((UhfPolarizability{inverted, ints.view(), jk}), std::runtime_error);
}
} // namespace
