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
        cycle.build_fock(density);
        EXPECT_NEAR(cycle.energy(), expected, 1e-8);
    };
    check(1, 8, -2.8552848241461866);
    check(2, 44, -100.07404902071546);
    check(4, 88, -200.14625717313217);
}

TEST(DhfCycle, NuclearGradientAtStationaryTiltedHF)
{
    // PySCF 2.15.1 scf.dhf.DHF, neutral HF/STO-3G at the coordinates below (Å).
    // Point nuclei, 1e guess, SSSS, no Gaunt/Breit, conv_check=False,
    // conv_tol=1e-11, conv_tol_grad=1e-8. The file is make_rdm1() after kernel(),
    // real then imaginary plane. Only the density is supplied to the cycle.
    using namespace ATV;
    cpu::Frame frame(2);
    frame.span(kAtom_atomic_number)[0] = 9;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0.;
    frame.span(kAtom_x)[1] = .31;
    frame.span(kAtom_y)[1] = -.42;
    frame.span(kAtom_z)[1] = .79;

    atv_test::Reference in("dhf_tilted_hf_density");
    cpu::scf::internal::DhfCycle cycle(frame, cpu::scf::BasisSet::STO3G, 0, {}, true, true);
    cycle.build_fock(atv_test::scf::spinor_matrix(in, 24));

    // kernel() [Hartree] and -nuc_grad_method().kernel() [Hartree/Bohr].
    EXPECT_NEAR(cycle.energy(), -98.64269482306302, 1e-8);
    constexpr double forces[2][3] = {{-0.003953928544541907, 0.00535693544764726, -0.010076140484965634},
                                     {0.003953928544541352, -0.00535693544764948, 0.010076140484958973}};
    const auto gradient = cycle.nuclear_gradient();
    ASSERT_EQ(gradient.shape(0), 2U);
    ASSERT_EQ(gradient.shape(1), 3U);
    for (int atom = 0; atom < 2; ++atom)
    {
        for (int d = 0; d < 3; ++d)
            EXPECT_NEAR(-gradient(atom, d), forces[atom][d], 2e-6) << "atom " << atom << ", axis " << d;
    }
}

TEST(DhfCycle, BuildFockRejectsWrongDensityShape)
{
    using namespace ATV::cpu::scf;
    internal::DhfCycle cycle(atv_test::scf::hcl(), BasisSet::Pople631G, 0, {}, false, true);
    EXPECT_THROW(cycle.build_fock(internal::zeros(30, 30)), std::invalid_argument);
}
