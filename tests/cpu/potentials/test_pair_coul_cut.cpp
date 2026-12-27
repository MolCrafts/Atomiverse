/// @file tests/cpu/potentials/test_pair_coul_cut.cpp
/// @brief Unit tests of `cpu::PairCoulCut` (cpu/potentials/pair_coul_cut.h):
///        the filtered pair list, the Coulomb energy and force, special
///        weights (1-4 scaling shared with PairLJCut through
///        `special_bonds_helpers.h`), the force/stress requests and the
///        ghost contract.
#include <gtest/gtest.h>

#include <cmath>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/pair_coul_cut.h"

#include "cpu/potentials/force_determinism_helpers.h"
#include "cpu/potentials/ghost_charge_helpers.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"

using namespace ATV;

namespace pot_test = atv_test::potentials;

TEST(PairCoulCut, LaunchUsesExplicitOwnerIndicesOfFilteredList) {
    for (bool filtered : {false, true}) {
        cpu::Frame frame(3);
        frame.box = cpu::Box::cubic(20.0);
        frame.span(kAtom_x)[0] = 7.0;
        frame.span(kAtom_x)[1] = 2.0;
        frame.span(kAtom_x)[2] = 0.0;
        for (int i = 0; i < 3; ++i) {
            frame.span(kAtom_charge)[i] = 1.0;
            frame.span(kAtom_tag)[i] = i + 1;
        }
        cpu::md::PairList pairs;
        pairs.inum = 1;
        pairs.ilist = {2};
        pairs.numneigh = {0, 0, 1};
        pairs.firstneigh = {0, 0, 0};
        pairs.neighbors = {1};
        pairs.total_pairs = 1;
        cpu::Context context;
        context.md.pair_list = &pairs;
        cpu::PairCoulCut coul(4.0);
        if (filtered)
            coul.set_special_bonds(0.0, 0.0, 0.5);
        coul.build({context, frame});
        coul.launch({context, frame, 0, 0, true, true});
        EXPECT_NEAR(frame.meta.get(kEnergy),
                    units::UnitSystem::lj().coulomb_constant() / 2.0, 1e-12);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 0.0);
        EXPECT_NEAR(frame.span(kAtom_fx)[2],
                    -units::UnitSystem::lj().coulomb_constant() / 4.0, 1e-12);
        coul.destroy({context, frame});
    }
}

TEST(PairCoulCut, LaunchKeepsExplicitImageCoordinatesOfFilteredRows) {
    for (bool filtered : {false, true}) {
        for (bool inside : {false, true}) {
            cpu::Frame frame(2);
            frame.box = cpu::Box::orthorhombic(7.6, 20.0, 20.0);
            frame.span(kAtom_x)[0] = 0.2;
            frame.span(kAtom_x)[1] = inside ? 3.8 : -3.8;
            frame.span(kAtom_charge)[0] = 1.0;
            frame.span(kAtom_charge)[1] = -1.0;
            cpu::md::PairList pairs;
            pairs.inum = 1;
            pairs.ilist = {0};
            pairs.numneigh = {1, 0};
            pairs.firstneigh = {0, 1};
            pairs.neighbors = {1};
            pairs.total_pairs = 1;
            cpu::Context context;
            context.md.pair_list = &pairs;
            cpu::PairCoulCut coul(3.77118);
            if (filtered)
                coul.set_special_bonds(0.0, 0.0, 0.5);
            coul.build({context, frame});
            coul.launch({context, frame, 0, 0, true, true});
            EXPECT_NEAR(frame.meta.get(kEnergy),
                        inside
                            ? -units::UnitSystem::lj().coulomb_constant() / 3.6
                            : 0.0,
                        1e-12);
            if (!inside) {
                EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 0.0);
                EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], 0.0);
                EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[0], 0.0);
            }
            coul.destroy({context, frame});
        }
    }
}

TEST(PairCoulCut, LaunchRefreshesFilteredCacheOnSourceAndBuild) {
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(20.0);
    frame.span(kAtom_x)[1] = 2.0;
    frame.span(kAtom_charge)[0] = 1.0;
    frame.span(kAtom_charge)[1] = -1.0;
    frame.span(kAtom_tag)[0] = 1;
    frame.span(kAtom_tag)[1] = 2;
    cpu::md::PairList populated;
    populated.inum = 2;
    populated.ilist = {0, 1};
    populated.numneigh = {1, 0};
    populated.firstneigh = {0, 1};
    populated.neighbors = {1};
    populated.total_pairs = 1;
    auto empty = populated;
    empty.numneigh = {0, 0};
    empty.firstneigh = {0, 0};
    empty.neighbors.clear();
    empty.total_pairs = 0;
    ASSERT_EQ(populated.version, 0u);
    ASSERT_EQ(empty.version, populated.version);
    cpu::Context context;
    context.md.pair_list = &populated;
    cpu::PairCoulCut coul(8.0);
    coul.set_special_bonds(0.0, 0.0, 0.5);
    coul.build({context, frame});
    auto evaluate = [&](cpu::md::PairList& source) {
        context.md.pair_list = &source;
        frame.meta.get(kEnergy) = 0;
        coul.launch({context, frame, 0, 0, false, false});
        return frame.meta.get(kEnergy);
    };
    const double expected = -units::UnitSystem::lj().coulomb_constant() / 2.0;
    EXPECT_NEAR(evaluate(populated), expected, 1e-12);
    EXPECT_DOUBLE_EQ(evaluate(empty), 0.0);
    EXPECT_NEAR(evaluate(populated), expected, 1e-12);

    // A new build invalidates the old cache even when its provider and
    // version are unchanged but the provider has been reinitialized.
    populated = empty;
    coul.build({context, frame});
    EXPECT_DOUBLE_EQ(evaluate(populated), 0.0);
    coul.destroy({context, frame});
    populated.numneigh = {1, 0};
    populated.firstneigh = {0, 1};
    populated.neighbors = {1};
    populated.total_pairs = 1;
    coul.build({context, frame});
    EXPECT_NEAR(evaluate(populated), expected, 1e-12);
    coul.destroy({context, frame});
}

TEST(PairCoulCut, LaunchMatchesCoulombEnergyAndAttractiveForce) {
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = 2.0;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    f.span(kAtom_charge)[0] = 1.0;
    f.span(kAtom_charge)[1] = -1.0;
    f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 1.0;
    f.span(kAtom_type)[0] = f.span(kAtom_type)[1] = 0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(20.0);

    cpu::md::PairList pairs;
    pairs.inum = 1;
    pairs.ilist = {0};
    pairs.numneigh = {1, 0};
    pairs.firstneigh = {0, 0};
    pairs.neighbors = {1};
    pairs.total_pairs = 1;
    pairs.version = 1;

    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    f.meta.get(kEnergy) = 0;
    f.span(kAtom_fx)[0] = f.span(kAtom_fy)[0] = f.span(kAtom_fz)[0] = 0;
    f.span(kAtom_fx)[1] = f.span(kAtom_fy)[1] = f.span(kAtom_fz)[1] = 0;

    cpu::PairCoulCut coul(10.0);
    coul.build({ctx, f});
    coul.launch({ctx, f, 0, 0});
    coul.destroy({ctx, f});

    const double r = 2.0;
    const double e_ref =
        units::UnitSystem::lj().coulomb_constant() * (1.0) * (-1.0) / r;
    EXPECT_NEAR(f.meta.get(kEnergy), e_ref, 1e-12);
    // Attractive: atom 0 pulled toward +x (positive force).
    EXPECT_GT(f.span(kAtom_fx)[0], 0.0);
    EXPECT_LT(f.span(kAtom_fx)[1], 0.0);
}

TEST(PairCoulCut, SetSpecialBondsZeroExcludesOneTwoPair) {
    // Water-like O-H pair: charges + topology, full 1-2 exclusion → E=0.
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = 1.0;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    f.span(kAtom_charge)[0] = -0.834;
    f.span(kAtom_charge)[1] = 0.417;
    f.span(kAtom_mass)[0] = 16.0;
    f.span(kAtom_mass)[1] = 1.0;
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_type)[1] = 1;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(20.0);
    f.clear_tag_index();
    f.rebuild_tag_index(0, f.nlocal());
    f.add_bond(1, 2, 0); // tags, not local indices
    f.build_special_list();

    cpu::md::PairList pairs;
    pairs.inum = 1;
    pairs.ilist = {0};
    pairs.numneigh = {1, 0};
    pairs.firstneigh = {0, 0};
    pairs.neighbors = {1};
    pairs.total_pairs = 1;
    pairs.version = 1;

    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    f.meta.get(kEnergy) = 0;
    f.span(kAtom_fx)[0] = f.span(kAtom_fy)[0] = f.span(kAtom_fz)[0] = 0;
    f.span(kAtom_fx)[1] = f.span(kAtom_fy)[1] = f.span(kAtom_fz)[1] = 0;

    cpu::PairCoulCut coul(10.0);
    coul.set_special_bonds(0.0, 0.0, 0.0);
    coul.build({ctx, f});
    coul.launch({ctx, f, 0, 0});
    coul.destroy({ctx, f});

    EXPECT_NEAR(f.meta.get(kEnergy), 0.0, 1e-14);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 0.0, 1e-14);
    EXPECT_NEAR(f.span(kAtom_fx)[1], 0.0, 1e-14);
}

TEST(PairCoulCut, SetSpecialBondsKeepsIntermolecularPair) {
    // Two O-like charges, no bonds → full Coulomb retained under specials.
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = 3.0;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    f.span(kAtom_charge)[0] = -0.834;
    f.span(kAtom_charge)[1] = -0.834;
    f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 16.0;
    f.span(kAtom_type)[0] = f.span(kAtom_type)[1] = 0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(20.0);
    f.build_special_list();

    cpu::md::PairList pairs;
    pairs.inum = 1;
    pairs.ilist = {0};
    pairs.numneigh = {1, 0};
    pairs.firstneigh = {0, 0};
    pairs.neighbors = {1};
    pairs.total_pairs = 1;
    pairs.version = 1;

    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    f.meta.get(kEnergy) = 0;
    f.span(kAtom_fx)[0] = f.span(kAtom_fy)[0] = f.span(kAtom_fz)[0] = 0;
    f.span(kAtom_fx)[1] = f.span(kAtom_fy)[1] = f.span(kAtom_fz)[1] = 0;

    cpu::PairCoulCut coul(10.0);
    coul.set_special_bonds(0.0, 0.0, 0.0);
    coul.build({ctx, f});
    coul.launch({ctx, f, 0, 0});
    coul.destroy({ctx, f});

    const double r = 3.0;
    const double e_ref =
        units::UnitSystem::lj().coulomb_constant() * (-0.834) * (-0.834) / r;
    EXPECT_NEAR(f.meta.get(kEnergy), e_ref, 1e-12);
}

TEST(PairCoulCut, LaunchRefreshesFilteredRowsOnSourceChange) {
    pot_test::expect_filtered_source_change(cpu::PairCoulCut{4});
}

TEST(PairCoulCut, SetSpecialBondsHalvesOneFourPair) {
    pot_test::expect_half_one_four_weight_halves_energy_and_force(
        [] { return cpu::PairCoulCut(20.0); });
}

TEST(PairCoulCut, SetSpecialBondsZeroExcludesOneFourPair) {
    auto f = pot_test::four_atom_chain();
    auto pairs = pot_test::only_14();
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    pot_test::zero_forces_energy(f);

    cpu::PairCoulCut coul(20.0);
    coul.set_special_bonds(0.0, 0.0, 0.0);
    coul.build({ctx, f});
    coul.launch({ctx, f, 0, 0});
    coul.destroy({ctx, f});

    EXPECT_NEAR(f.meta.get(kEnergy), 0.0, 1e-15);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 0.0, 1e-15);
    EXPECT_NEAR(f.span(kAtom_fx)[3], 0.0, 1e-15);
}

TEST(PairCoulCut, LaunchReadsChangedChargesWithConstantAndShellWeight) {
    auto f = pot_test::four_atom_chain();
    auto pairs = pot_test::only_14();
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    cpu::PairCoulCut pair(7);
    pair.set_special_bonds(0, 0, 0.25).set_coulomb_constant(2);
    pair.build({ctx, f});
    for (double charge : {-1.0, 0.0, 0.5}) {
        f.span(kAtom_charge)[3] = charge;
        pot_test::zero_forces_energy(f);
        pair.launch({ctx, f, 0, 0});
        const double r = f.span(kAtom_x)[3];
        EXPECT_NEAR(f.meta.get(kEnergy), 0.5 * charge / r, 1e-12);
        EXPECT_NEAR(f.span(kAtom_fx)[0], -0.5 * charge / (r * r), 1e-12);
    }
    pair.destroy({ctx, f});
}

TEST(PairCoulCut, LaunchAppliesForceAndStressRequestsIndependently) {
    pot_test::expect_force_and_stress_requests_independent(
        cpu::PairCoulCut{pot_test::kVirialCutoff});
}

TEST(PairCoulCut, DeclareGhostsReadsChargeAtStableFreshness) {
    const cpu::PairCoulCut coul_cut{/*cutoff=*/9.0};
    pot_test::expect_declares_ghost_charge_read_at_stable_freshness(coul_cut);
}

#ifdef _OPENMP
TEST(PairCoulCut, LaunchWithSpecialsOnFourThreadsMatchesOneThread) {
    const int n = pot_test::kThreadedAtoms, ghosts = pot_test::kThreadedGhosts;
    const auto pairs = pot_test::all_pairs_half_list(n);
    for (bool specials : {false, true}) {
        auto make = [specials] {
            cpu::PairCoulCut c(60.0);
            if (specials)
                c.set_special_bonds(0.0, 0.0, 0.8333);
            return c;
        };
        const auto one = pot_test::run_threaded(
            make, 1, pot_test::threaded_molecule(n, ghosts), pairs);
        const auto many = pot_test::run_threaded(
            make, 4, pot_test::threaded_molecule(n, ghosts), pairs);
        pot_test::expect_threaded_close(many, one);
    }
}
#endif
