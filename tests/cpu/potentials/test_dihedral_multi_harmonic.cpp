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

TEST(DihedralMultiHarmonic,
     LaunchRejectsUncoveredTypesBeforeWritingAndRetries) {
    auto f = pot_test::make_all_trans_alkane(5, 20);
    cpu::Context ctx;
    cpu::LaunchContext launch{ctx, f, 0, 0};
    cpu::DihedralMultiHarmonic term({{2., 1.}});
    term.build({ctx, f});
    f.meta.get(kEnergy) = 7;
    f.meta.get(kEnergyDihedral) = 3;
    f.span(kAtom_fz)[0] = 11;
    f.span(kAtom_z)[0] += 0.2;
    for (int bad : {-1, 1}) {
        f.span(kAtom_dihedral_type)(2, 0) = bad;
        EXPECT_THROW(term.launch(launch), std::invalid_argument);
        EXPECT_EQ(f.meta.get(kEnergy), 7);
        EXPECT_EQ(f.meta.get(kEnergyDihedral), 3);
        EXPECT_EQ(f.span(kAtom_fz)[0], 11);
    }
    f.span(kAtom_dihedral_type)(2, 0) = 0;
    term.launch(launch);
    EXPECT_GT(f.meta.get(kEnergy), 9);
    term.destroy({ctx, f});

    cpu::DihedralMultiHarmonic empty({});
    empty.build({ctx, f});
    EXPECT_THROW(empty.launch(launch), std::invalid_argument);
    empty.destroy({ctx, f});
}

TEST(DihedralMultiHarmonic, LaunchAcceptsZeroAndEmptyRowsWithActiveRows) {
    auto f = pot_test::make_all_trans_alkane(6, 20);
    f.span(kAtom_dihedral_type)(2, 0) = 1;
    f.span(kAtom_dihedral_type)(3, 0) = 2;
    cpu::Context ctx;
    cpu::DihedralMultiHarmonic term({{2.}, {0., 0.}, {}});
    term.build({ctx, f});
    f.meta.get(kEnergy) = 0;
    term.launch({ctx, f, 0, 0});
    EXPECT_EQ(f.meta.get(kEnergy), 2);
    term.destroy({ctx, f});
}

TEST(DihedralMultiHarmonic, LaunchChecksPartnersEvenForInactiveRows) {
    auto f = pot_test::make_all_trans_alkane(4, 20);
    f.span(kAtom_dihedral_atom)(1, 0) = 99;
    cpu::Context ctx;
    cpu::DihedralMultiHarmonic term({{0., 0.}});
    term.build({ctx, f});
    EXPECT_THROW(term.launch({ctx, f, 0, 0}), std::runtime_error);
    f.span(kAtom_dihedral_atom)(1, 0) = 0;
    EXPECT_NO_THROW(term.launch({ctx, f, 0, 0}));
    term.destroy({ctx, f});
}
