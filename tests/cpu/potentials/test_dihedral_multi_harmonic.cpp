/// @file tests/cpu/potentials/test_dihedral_multi_harmonic.cpp
/// @brief Unit tests of `cpu::DihedralMultiHarmonic`
///        (cpu/potentials/dihedral_multi_harmonic.h): the energy of an
///        all-trans chain, the finite-difference force check shared with the
///        other bonded styles (`bonded_fd_helpers.h`) and the per-term energy
///        bookkeeping (`energy_term_helpers.h`).

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/dihedral_multi_harmonic.h"

#include "cpu/potentials/alkane_chain_helpers.h"
#include "cpu/potentials/bonded_fd_helpers.h"
#include "cpu/potentials/energy_term_helpers.h"

using namespace ATV;

namespace pot_test = atv_test::potentials;

TEST(DihedralMultiHarmonic, LaunchEnergyAtTransIsConstantOffset) {
    // Dreiding-UA multi-harmonic V(180°) = C0 - C1 + C2 - C3 + C4
    //                                    = 1.73 + 4.49 + 0.776 − 6.99 + 0
    //                                    = 0.006 kcal/mol per dihedral
    // (a baked-in offset of the Tschopp 2010 fit; nonzero unlike OPLS).
    cpu::Frame fresh = pot_test::make_all_trans_alkane(20, 50.0);

    cpu::Context ctx;
    cpu::BuildContext bctx{ctx, fresh};
    cpu::LaunchContext lctx{ctx, fresh, 0, 0};
    cpu::DihedralMultiHarmonic dih({pot_test::alkane_dihedral_Cn_eV()});
    dih.build(bctx);

    fresh.meta.get(kEnergy) = 0;
    dih.launch(lctx);
    dih.destroy({ctx, fresh});

    const double expected = 17.0 * 0.006 / 23.060547830619026;
    EXPECT_NEAR(fresh.meta.get(kEnergy), expected, 1e-6)
        << "17 dihedrals at trans should give the Dreiding-UA constant "
        << "offset ~4.4e-3 eV (not 0 — OPLS used to set this to 0 by "
        << "construction; Dreiding-UA does not).";
}

TEST(DihedralMultiHarmonic, LaunchForceMatchesEnergyGradient) {
    pot_test::expect_force_matches_energy_gradient(
        "cpu::DihedralMultiHarmonic",
        [] {
            return cpu::DihedralMultiHarmonic({{0.1, -0.2, 0.05, 0.3, -0.1}});
        },
        1e-6);
}

TEST(DihedralMultiHarmonic, LaunchBooksEnergyToItsOwnTerm) {
    // Constants of the MSU-PE Dreiding-UA set-up, chosen so the style returns
    // a non-trivial energy on the off-equilibrium fragment.
    cpu::DihedralMultiHarmonic c{
        {std::vector<double>{0.5, 0.0, 0.0, 0.0, 0.0}}};
    pot_test::expect_energy_booked_to_term(c, kEnergyDihedral);
}
