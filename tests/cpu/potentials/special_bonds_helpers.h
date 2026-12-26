/// @file tests/cpu/potentials/special_bonds_helpers.h
/// @brief Amber-style special_bonds 1-4 scaling check shared by
///        test_pair_lj_cut.cpp and test_pair_coul_cut.cpp.
///
/// A four-atom A-B-C-D chain makes A–D a 1-4 pair through
/// `build_special_list`, and a pair list holding only that pair isolates it.
#pragma once

#include <algorithm>
#include <cmath>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

namespace atv_test {
namespace potentials {

/// @brief Four atoms: A-B-C-D chain so A–D is 1-4 via build_special_list;
///        +1 e on A, -1 e on D.
inline ATV::cpu::Frame four_atom_chain() {
    using namespace ATV;
    cpu::Frame f(4);
    for (int i = 0; i < 4; ++i) {
        f.span(kAtom_x)[i] = 1.5 * i;
        f.span(kAtom_y)[i] = 0;
        f.span(kAtom_z)[i] = 0;
        f.span(kAtom_mass)[i] = 12.0;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_tag)[i] = i; // dense tags 0..3
        f.span(kAtom_charge)[i] = (i == 0) ? 1.0 : (i == 3) ? -1.0 : 0.0;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    f.box = cpu::Box::cubic(40.0);
    f.clear_tag_index();
    f.rebuild_tag_index(0, 4);
    f.add_bond(0, 1, 0);
    f.add_bond(1, 2, 0);
    f.add_bond(2, 3, 0);
    f.build_special_list();
    return f;
}

/// @brief Pair list containing only the 1-4 pair (atoms 0 and 3).
inline ATV::cpu::md::PairList only_14() {
    ATV::cpu::md::PairList pairs;
    pairs.inum = 4;
    pairs.ilist = {0, 1, 2, 3};
    pairs.numneigh = {1, 0, 0, 0};
    pairs.firstneigh = {0, 1, 1, 1};
    pairs.neighbors = {3};
    pairs.total_pairs = 1;
    pairs.version = 1;
    return pairs;
}

inline void zero_forces_energy(ATV::cpu::Frame& f) {
    using namespace ATV;
    f.meta.get(kEnergy) = 0;
    f.meta.get(kEnergyPair) = 0;
    for (int i = 0; i < f.nlocal(); ++i) {
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
}

/// @brief `set_special_bonds(0, 0, 0.5)` halves the energy and force of the
///        1-4 pair against `set_special_bonds(1, 1, 1)`.
///
/// @param make Builds a fresh style with every special weight at its default.
template <class Make>
void expect_half_one_four_weight_halves_energy_and_force(Make make) {
    using namespace ATV;
    auto f = four_atom_chain();
    auto pairs = only_14();
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;

    zero_forces_energy(f);
    auto full = make();
    full.set_special_bonds(1.0, 1.0, 1.0);
    full.build({ctx, f});
    full.launch({ctx, f, 0, 0});
    full.destroy({ctx, f});
    const double e_full = f.meta.get(kEnergy);
    const double fx0_full = f.span(kAtom_fx)[0];
    ASSERT_NE(e_full, 0.0);

    zero_forces_energy(f);
    pairs.version = 2; // force rebuild
    auto half = make();
    half.set_special_bonds(0.0, 0.0, 0.5);
    half.build({ctx, f});
    half.launch({ctx, f, 0, 0});
    half.destroy({ctx, f});
    const double e_half = f.meta.get(kEnergy);
    const double fx0_half = f.span(kAtom_fx)[0];

    EXPECT_NEAR(e_half, 0.5 * e_full, 1e-12 * std::abs(e_full));
    EXPECT_NEAR(fx0_half, 0.5 * fx0_full,
                1e-10 * std::max(1.0, std::abs(fx0_full)));
}

/// Change the source without advancing its version. The new second row
/// contains eight ordinary partners and one retained 1–4 after filtering.
template <class Pair>
void expect_filtered_source_change(Pair pair) {
    using namespace ATV;
    cpu::Frame f(13);
    f.box = cpu::Box::cubic(40);
    for (int i = 0; i < 13; ++i) {
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_charge)[i] = 1;
        f.span(kAtom_x)[i] = i == 0 ? 0 : 2;
    }
    f.rebuild_tag_index(0, f.nlocal());
    for (int i = 0; i < 3; ++i)
        f.add_bond(i, i + 1, 0);
    f.build_special_list();
    cpu::md::PairList first;
    first.inum = 1;
    first.ilist = {4};
    first.numneigh.assign(13, 0);
    first.numneigh[4] = 1;
    first.firstneigh.assign(13, 0);
    first.neighbors = {0};
    first.total_pairs = 1;
    auto second = first;
    second.inum = 2;
    second.ilist.push_back(0);
    second.firstneigh[0] = 1;
    second.numneigh[0] = 11;
    second.neighbors = {0, 1, 5, 6, 7, 3, 8, 9, 10, 11, 12, 2};
    second.total_pairs = 12;
    cpu::Context ctx;
    for (double weight : {0.5, 1.0}) {
        pair.set_special_bonds(0, 0, weight);
        ctx.md.pair_list = &first;
        pair.build({ctx, f});
        zero_forces_energy(f);
        f.meta.get(kStress).fill(0);
        pair.launch({ctx, f, 0, 0, true, true});
        const double energy = f.meta.get(kEnergy);
        const double force = f.span(kAtom_fx)[0];
        const double stress = f.meta.get(kStress)[0];
        ASSERT_NE(energy, 0);
        ASSERT_NE(stress, 0);
        ctx.md.pair_list = &second;
        for (bool request : {false, true}) {
            zero_forces_energy(f);
            f.meta.get(kStress).fill(0);
            pair.launch({ctx, f, 0, 0, true, request});
            EXPECT_NEAR(f.meta.get(kEnergy), (9 + weight) * energy, 1e-12);
            EXPECT_NEAR(f.span(kAtom_fx)[0], (9 + weight) * force, 1e-12);
            EXPECT_NEAR(f.span(kAtom_fx)[3], -weight * force, 1e-12);
            EXPECT_NEAR(f.meta.get(kStress)[0],
                        request ? (9 + weight) * stress : 0, 1e-12);
        }
        // Migration can grow the owner count beyond the filter cache.
        // Leave the new owners off the list to isolate the same pairs.
        const int owners = f.capacity() + 1;
        f.grow(owners);
        f.set_nlocal(owners);
        ++second.version;
        zero_forces_energy(f);
        f.meta.get(kStress).fill(0);
        pair.launch({ctx, f, 0, 0, true, true});
        EXPECT_NEAR(f.meta.get(kEnergy), (9 + weight) * energy, 1e-12);
        EXPECT_NEAR(f.span(kAtom_fx)[3], -weight * force, 1e-12);
        EXPECT_NEAR(f.meta.get(kStress)[0], (9 + weight) * stress, 1e-12);
        f.set_nlocal(13);
        pair.destroy({ctx, f});
    }
}

} // namespace potentials
} // namespace atv_test
