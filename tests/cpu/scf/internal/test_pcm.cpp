#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/pcm.h"

#include <gtest/gtest.h>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf::internal {

TEST(Pcm, PrepareTransformsEveryTesseraFromCartesianDimensions) {
    Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 8;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] =
        0;
    const AtomList atoms(frame, 0);
    const ShellList basis(atoms, BasisSet::Def2TZVPPD);
    xt::xtensor<double, 2> c2s;
    (void)IntegralWorkspace::overlap(basis, &c2s);
    ASSERT_GT(c2s.shape(0), c2s.shape(1));

    Pcm pcm(atoms.atoms, 78.4, 1.2, 0, 6);
    ASSERT_EQ(pcm.n_tesserae(), 6);
    pcm.prepare(basis.shells);
    const auto cart = pcm.update_nuclear_only().V_pcm;
    const auto expected =
        xt::linalg::dot(xt::transpose(c2s), xt::linalg::dot(cart, c2s));

    pcm.prepare(basis.shells, c2s);
    const auto spherical = pcm.update_nuclear_only().V_pcm;
    ASSERT_EQ(spherical.shape(0), expected.shape(0));
    ASSERT_EQ(spherical.shape(1), expected.shape(1));
    EXPECT_LT(xt::amax(xt::abs(spherical - expected))(), 1e-12);
}

} // namespace ATV::cpu::scf::internal
