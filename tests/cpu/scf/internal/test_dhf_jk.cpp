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
    const internal::DhfJK jk(ints.view(), internal::dhf_spinors(ints.view()));
    const auto [j, k] = jk.compute(atv_test::scf::spinor_matrix(in, 60));
    for (const auto* block : {&j, &k})
    {
        const auto reference = atv_test::scf::spinor_matrix(in, 60);
        EXPECT_LE(xt::amax(xt::abs(*block - reference))(), 1e-8);
    }
}
