#pragma once

#include "atomiverse/cpu/potentials/pair_damped_coulomb.h"
#include "cpu/potentials/special_bonds_helpers.h"
#include <limits>

namespace atv_test::potentials {
template <class Pair>
void expect_damping_domain() {
    constexpr auto inf = std::numeric_limits<double>::infinity();
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    for (double bad : {-1., inf, nan}) {
        EXPECT_THROW(Pair(bad, 4), std::invalid_argument);
        EXPECT_THROW(Pair(0, bad), std::invalid_argument);
    }
    EXPECT_THROW(Pair(0, 0), std::invalid_argument);
}

template <class Pair>
void expect_shell_domain() {
    Pair pair(0, 4);
    EXPECT_THROW(pair.set_special_bonds(-1, 0, 0), std::invalid_argument);
    EXPECT_THROW(pair.set_special_bonds(0, 1.1, 0), std::invalid_argument);
    EXPECT_THROW(
        pair.set_special_bonds(0, 0, std::numeric_limits<double>::quiet_NaN()),
        std::invalid_argument);
}

template <class Pair>
void expect_unresolved_shells_rejected() {
    using namespace ATV;
    for (int capacity : {0, 4}) {
        cpu::Frame f(3);
        for (int i = 0; i < 3; ++i)
            f.span(kAtom_tag)[i] = i;
        f.rebuild_tag_index(0, 3);
        f.reserve_topology(1, 0, 0, capacity);
        f.add_bond(1, 2, 0);
        cpu::Context ctx;
        Pair pair(0, 4);
        pair.set_special_bonds(1, 1, 0);
        EXPECT_THROW(pair.build({ctx, f}), std::invalid_argument);
    }
}

template <class Pair>
void expect_isolated_self() {
    using namespace ATV;
    cpu::Frame f(2);
    f.set_nlocal(1);
    f.set_nghost(1);
    f.span(kAtom_charge)[0] = 2;
    f.span(kAtom_charge)[1] = 2;
    cpu::Context ctx;
    cpu::md::PairList pairs;
    ctx.md.pair_list = &pairs;
    Pair pair(.25, 4);
    pair.build({ctx, f});
    pair.launch({ctx, f, 0, 0, true, true});
    const double b = .5 / std::sqrt(std::numbers::pi);
    const double h = std::erfc(1.) / 4;
    const double e =
        std::is_same_v<Pair, cpu::PairCoulDSF> ? 2 * h + b / std::exp(1.) : h;
    EXPECT_NEAR(f.meta.get(kEnergy), -2 * (e + b), 1e-13);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], 0);
    pair.destroy({ctx, f});
}

// At alpha=0, a zero shell removes the 1/r term (up to DSF's
// polynomial residual). The force shift survives for both laws.
template <class Pair>
void expect_shifted_exclusion() {
    using namespace ATV;
    constexpr bool dsf = std::is_same_v<Pair, cpu::PairCoulDSF>;
    constexpr double residual = dsf ? -1e-9 : 0;
    constexpr double shift = dsf ? 0.5 : 0.25;
    auto f = four_atom_chain();
    auto pairs = only_14();
    pairs.inum = 1; // self terms include owners without rows
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    Pair pair(0, 4);
    pair.set_special_bonds(1, 1, 0).set_coulomb_constant(2);
    pair.build({ctx, f});
    for (double r : {2., 4., 5.}) {
        f.span(kAtom_x)[3] = r;
        for (double q : {-1., 0., 0.5}) {
            f.span(kAtom_charge)[3] = q;
            zero_forces_energy(f);
            f.meta.get(kStress) = {};
            pair.launch({ctx, f, 0, 0, true, true});
            const double self = -shift * (1 + q * q);
            const double energy =
                r < 4 ? 2 * q * (residual / r - shift + (dsf ? r / 16 : 0)) : 0;
            const double fx =
                r < 4 ? 2 * q * (1. / 16 - residual / (r * r)) : 0;
            EXPECT_NEAR(f.meta.get(kEnergy), self + energy, 1e-13);
            EXPECT_NEAR(f.meta.get(kEnergyPair), self + energy, 1e-13);
            EXPECT_NEAR(f.span(kAtom_fx)[0], fx, 1e-13);
            EXPECT_NEAR(f.span(kAtom_fx)[3], -fx, 1e-13);
            EXPECT_NEAR(f.meta.get(kStress)[0], -r * fx, 1e-13);
        }
    }
    pair.destroy({ctx, f});
}
} // namespace atv_test::potentials
