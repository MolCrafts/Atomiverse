#include "atomiverse/cpu/scf/internal/dhf.h"
#include "cpu/scf/dhf_helpers.h"
#include <gtest/gtest.h>

TEST(DhfCycle, BuildFockMatchesPointNucleusTotals)
{
    // PySCF 2.15.1, neutral point nuclei at point_molecule(), 6-31G.
    // DHF.kernel(dm0=init_guess_by_1e()), with_ssss=True, full metric at
    // 1e-9, conv_check=False, energy/gradient thresholds 1e-11/1e-8 Ha.
    // One Fock build at each converged make_rdm1() must recover e_tot.
    using namespace ATV::cpu::scf;
    atv_test::Reference in("dhf_density");
    const auto check = [&](int atoms, int spinors, double expected) {
        SCOPED_TRACE(atoms);
        internal::DhfCycle cycle(atv_test::scf::point_molecule(atoms), BasisSet::Pople631G, 0, {}, false, true);
        const auto density = atv_test::scf::spinor_matrix(in, spinors);
        EXPECT_NEAR(cycle.build_fock(density), expected, 1e-8);
    };
    check(1, 8, -2.8552848241461866);
    check(2, 44, -100.07404902071546);
    check(4, 88, -200.14625717313217);
}
