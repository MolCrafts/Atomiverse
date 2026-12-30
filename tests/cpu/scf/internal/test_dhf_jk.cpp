#include "atomiverse/cpu/scf/internal/dhf_attraction.h"
#include "atomiverse/cpu/scf/internal/dhf_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "cpu/scf/dhf_helpers.h"
#include <gtest/gtest.h>

TEST(DhfJK, ComputeMatchesComplexCoreDensityContraction)
{
    // PySCF 2.15.1 HCl/6-31G at hcl(), zeta Cl=4e8, H=2e9 Bohr^-2.
    // DHF.init_guess_by_1e() then get_jk_coulomb(hermi=1,coulomb_allow='SSLL').
    using namespace ATV::cpu::scf;
    atv_test::Reference in("dhf_jk");
    const internal::IntegralWorkspace ints{atv_test::scf::hcl(), BasisSet::Pople631G};
    internal::DhfJK jk(ints.view(), internal::dhf_spinors(ints.view()), false);
    auto density = atv_test::scf::spinor_matrix(in, 60);
    const auto& [j, k] = jk.compute(density);
    for (const auto* block : {&j, &k})
    {
        const auto reference = atv_test::scf::spinor_matrix(in, 60);
        EXPECT_LE(xt::amax(xt::abs(*block - reference))(), 1e-8);
    }
    const auto* j_data = j.data();
    const auto* k_data = k.data();
    // Both contractions are linear. A zero density must clear all spin blocks.
    density.fill(0.);
    const auto& [j_zero, k_zero] = jk.compute(density);
    EXPECT_EQ(j_data, j_zero.data());
    EXPECT_EQ(k_data, k_zero.data());
    EXPECT_EQ(xt::amax(xt::abs(j_zero))(), 0.);
    EXPECT_EQ(xt::amax(xt::abs(k_zero))(), 0.);
}
