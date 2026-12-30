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

TEST(DhfJK, ComputeIncludesPureSmallComponentCoulombAndExchange)
{
    // PySCF 2.15.1, point He and off-axis HF (Bohr below), 6-31G.
    // DHF.init_guess_by_1e(), get_jk_coulomb(hermi=1): D, J, K and
    // SSSS minus SSLL for J and K. Each plane is row-major.
    using namespace ATV::cpu::scf;
    atv_test::Reference in("dhf_ssss");
    for (int count : {1, 2})
    {
        const auto frame = atv_test::scf::point_molecule(count);
        const internal::IntegralWorkspace ints{frame, BasisSet::Pople631G};
        const auto u = internal::dhf_spinors(ints.view());
        internal::DhfJK full(ints.view(), u, true);
        internal::DhfJK mixed(ints.view(), u, false);
        const int n = 4 * ints.n_basis;
        auto density = atv_test::scf::spinor_matrix(in, n);
        const auto& [j, k] = full.compute(density);
        const auto& [jm, km] = mixed.compute(density);
        for (const auto* matrix : {&j, &k})
        {
            const auto ref = atv_test::scf::spinor_matrix(in, n);
            EXPECT_LE(xt::amax(xt::abs(*matrix - ref))(), 1e-8);
            EXPECT_LE(xt::amax(xt::abs(*matrix - internal::adjoint(*matrix)))(), 1e-12);
        }
        for (const auto& delta : {internal::ComplexMatrix(j - jm), internal::ComplexMatrix(k - km)})
        {
            const auto ref = atv_test::scf::spinor_matrix(in, n);
            EXPECT_GT(xt::amax(xt::abs(ref))(), 1e-12);
            EXPECT_LE(xt::amax(xt::abs(delta - ref))(), 1e-12);
        }
        // Gaunt is independent of the Coulomb truncation, including in the shared SS exchange block.
        internal::DhfJK full_gaunt(ints.view(), u, true, true);
        internal::DhfJK mixed_gaunt(ints.view(), u, false, true);
        const auto& [jg, kg] = full_gaunt.compute(density);
        const auto& [jmg, kmg] = mixed_gaunt.compute(density);
        EXPECT_LE(xt::amax(xt::abs((jg - jmg) - (j - jm)))(), 1e-12);
        EXPECT_LE(xt::amax(xt::abs((kg - kmg) - (k - km)))(), 1e-12);
        density.fill(0.);
        const auto& [j0, k0] = full.compute(density);
        EXPECT_EQ(xt::amax(xt::abs(j0))(), 0.);
        EXPECT_EQ(xt::amax(xt::abs(k0))(), 0.);
    }
}

TEST(DhfJK, ComputeGauntMatchesDirectAndExchange)
{
    // PySCF 2.15.1, point F(0,0,0) H(.35,.48,1.62) Bohr, STO-3G.
    // x_r = sin(.71r) + i cos(1.13r), r=1..24. P=xx†/8, then J,K from
    // dhf._call_veff_gaunt_breit(m,P,hermi=1,mf_opt=None,with_breit=False).
    using namespace ATV;
    namespace internal = ATV::cpu::scf::internal;
    using namespace ATV::cpu::scf;
    cpu::Frame frame(2);
    frame.span(kAtom_atomic_number)[0] = 9;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0.;
    frame.span(kAtom_x)[1] = .35 * units::kBohrInAngstrom;
    frame.span(kAtom_y)[1] = .48 * units::kBohrInAngstrom;
    frame.span(kAtom_z)[1] = 1.62 * units::kBohrInAngstrom;
    const internal::IntegralWorkspace ints{frame, BasisSet::STO3G};
    atv_test::Reference in("dhf_gaunt");
    const auto p = atv_test::scf::spinor_matrix(in, 24);
    const auto dj = atv_test::scf::spinor_matrix(in, 24);
    const auto dk = atv_test::scf::spinor_matrix(in, 24);
    const auto u = internal::dhf_spinors(ints.view());
    for (bool with_ssss : {false, true})
    {
        internal::DhfJK coulomb(ints.view(), u, with_ssss);
        const auto& [j0, k0] = coulomb.compute(p);
        for (const auto bytes : {0U, 1024U * 1024U})
        {
            internal::DhfJK magnetic(ints.view(), u, with_ssss, true, bytes);
            const auto& [j, k] = magnetic.compute(p);
            EXPECT_LE(xt::amax(xt::abs(j - j0 - dj))(), 1e-8);
            EXPECT_LE(xt::amax(xt::abs(k - k0 - dk))(), 1e-8);
            for (const auto* block : {&j, &k})
            {
                for (int a = 0; a < 24; ++a)
                {
                    for (int b = 0; b <= a; ++b)
                        EXPECT_EQ((*block)(a, b), std::conj((*block)(b, a)));
                }
            }
            auto zero = p;
            zero.fill(0.);
            const auto& [j_zero, k_zero] = magnetic.compute(zero);
            EXPECT_EQ(xt::amax(xt::abs(j_zero))(), 0.);
            EXPECT_EQ(xt::amax(xt::abs(k_zero))(), 0.);
        }
    }
}
