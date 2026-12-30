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
    using ATV::kAtom_atomic_number;
    using ATV::kAtom_x;
    using ATV::kAtom_y;
    using ATV::kAtom_z;
    using namespace ATV::cpu::scf;
    atv_test::Reference in("dhf_ssss");
    for (int count : {1, 2})
    {
        ATV::cpu::Frame frame(count);
        frame.span(kAtom_atomic_number)[0] = count == 1 ? 2 : 9;
        frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0.;
        if (count == 2)
        {
            frame.span(kAtom_atomic_number)[1] = 1;
            frame.span(kAtom_x)[1] = .4 * ATV::units::kBohrInAngstrom;
            frame.span(kAtom_y)[1] = .65 * ATV::units::kBohrInAngstrom;
            frame.span(kAtom_z)[1] = 1.55 * ATV::units::kBohrInAngstrom;
        }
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
        density.fill(0.);
        const auto& [j0, k0] = full.compute(density);
        EXPECT_EQ(xt::amax(xt::abs(j0))(), 0.);
        EXPECT_EQ(xt::amax(xt::abs(k0))(), 0.);
    }
}
