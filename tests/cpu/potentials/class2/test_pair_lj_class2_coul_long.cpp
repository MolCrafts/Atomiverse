#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/class2/pair_lj_class2_coul_long.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
using namespace ATV;
namespace {
constexpr std::array<double, 3> ordinary{1, 1, 1};

// Expose a single half-list slot. The bond graph can still span all four atoms.
struct PairSlot {
    cpu::Frame frame{4};
    cpu::Context runtime;
    cpu::md::PairList list;
    PairSlot() {
        frame.box = cpu::Box::cubic(32);
        for (int i = 0; i < frame.nlocal(); ++i)
            frame.span(kAtom_tag)[i] = i;
        frame.clear_tag_index();
        frame.rebuild_tag_index(0, frame.nlocal());
        list.inum = 4;
        list.ilist = {0, 1, 2, 3};
        list.numneigh = {1, 0, 0, 0};
        list.firstneigh = {0, 1, 1, 1};
        list.neighbors = {1};
        list.total_pairs = 1;
        runtime.md.pair_list = &list;
    }
    void evaluate(cpu::PairLJClass2CoulLong& pair, int j, double r) {
        frame.span(kAtom_x)[j] = r;
        std::fill_n(frame.span(kAtom_fx).data(), frame.nlocal(), 0);
        frame.meta.get(kEnergy) = 0;
        frame.meta.get(kEnergyPair) = 0;
        frame.meta.get(kStress).fill(0);
        list.neighbors[0] = j;
        ++list.version;
        pair.launch({runtime, frame, 0, 0, true, true});
    }
};
} // namespace
TEST(PairLJClass2CoulLong, LaunchMinimumAndSixthPower) {
    PairSlot s;
    s.frame.span(kAtom_type)[1] = 3;
    const double s6 = (std::pow(2., 6) + std::pow(3., 6)) / 2;
    const double sigma = std::pow(s6, 1. / 6),
                 eps = std::sqrt(2. * 8.) * 8 * 27 / s6;
    std::vector<LJTypeCoeff> rows{{0, 0, 2, 2, 5}, {3, 3, 8, 3, 7}};
    const double mixed_cut =
        std::pow((std::pow(5., 6) + std::pow(7., 6)) / 2, 1. / 6);
    for (bool override_pair : {false, true}) {
        if (override_pair)
            rows.push_back({3, 0, 0.7, 1.9, 6.1});
        cpu::PairLJClass2CoulLong pair(rows, 0.3, 8, ordinary, ordinary, false);
        pair.build({s.runtime, s.frame});
        const double e = override_pair ? 0.7 : eps,
                     sig = override_pair ? 1.9 : sigma;
        s.evaluate(pair, 1, sig);
        EXPECT_NEAR(s.frame.meta.get(kEnergyPair), -e, 2e-13);
        EXPECT_NEAR(s.frame.span(kAtom_fx)[0], 0, 2e-13);
        const double rc = override_pair ? 6.1 : mixed_cut;
        for (double r : {rc - 1e-8, rc + 1e-8}) {
            s.evaluate(pair, 1, r);
            const double a = std::pow(sig / r, 9), b = std::pow(sig / r, 6);
            EXPECT_NEAR(s.frame.meta.get(kEnergy),
                        r < rc ? e * (2 * a - 3 * b) : 0, 1e-13);
            EXPECT_NEAR(s.frame.span(kAtom_fx)[0],
                        r < rc ? -18 * e * (a - b) / r : 0, 1e-13);
        }
    }
}
TEST(PairLJClass2CoulLong, LaunchExceptionAtCutoff) {
    PairSlot s;
    for (int i = 0; i < 3; ++i)
        s.frame.add_bond(i, i + 1, 1);
    s.frame.build_special_list();
    std::fill_n(s.frame.span(kAtom_charge).data(), s.frame.nlocal(), 1);
    const std::array<double, 3> lj{0, 0.25, 1}, coul{0, 0.5, 1};
    cpu::PairLJClass2CoulLong pair({{0, 0, 0.5, 2}}, 0.3, 5, lj, coul, false);
    pair.build({s.runtime, s.frame});
    for (bool ring : {false, true}) {
        if (ring) {
            s.frame.add_bond(3, 0, 1);
            s.frame.build_special_list();
        }
        for (int j = 1; j <= 3; ++j)
            for (double r : {4.999999, 5., 5.000001}) {
                const int tier = ring && j == 3 ? 0 : j - 1;
                s.evaluate(pair, j, r);
                const double lj9 = std::pow(2 / r, 9), lj6 = std::pow(2 / r, 6);
                const double screen = std::erfc(0.3 * r) - (1 - coul[tier]);
                const double energy =
                    0.5 * lj[tier] * (2 * lj9 - 3 * lj6) + screen / r;
                const double fx = -9 * lj[tier] * (lj9 - lj6) / r
                                  - screen / (r * r)
                                  - 0.6 * std::exp(-0.09 * r * r)
                                        / (std::sqrt(std::numbers::pi) * r);
                EXPECT_NEAR(s.frame.meta.get(kEnergy), r < 5 ? energy : 0,
                            1e-13);
                EXPECT_NEAR(s.frame.span(kAtom_fx)[0], r < 5 ? fx : 0, 1e-13);
            }
    }
}
TEST(PairLJClass2CoulLong, LaunchTwoVolumes) {
    PairSlot s;
    cpu::PairLJClass2CoulLong pair({{0, 0, 0.75, 2}}, 0.3, 5, ordinary,
                                   ordinary, true);
    pair.build({s.runtime, s.frame});
    // Four atoms of this type give N_i^2=16; the sole list slot is outside cutoff.
    const double c = 2 * std::numbers::pi * 16 * 0.75 * 64 / std::pow(5., 6);
    for (int side : {32, 40}) {
        s.frame.box = cpu::Box::cubic(side);
        s.evaluate(pair, 1, 6.);
        const double v = s.frame.box.volume();
        const double energy = c * (8 - 3 * 125) / (3 * v);
        EXPECT_NEAR(s.frame.meta.get(kEnergy), energy, 1e-16);
        EXPECT_NEAR(s.frame.meta.get(kEnergyPair), energy, 1e-16);
        for (int i = 0; i < 6; ++i)
            EXPECT_NEAR(s.frame.meta.get(kStress)[i],
                        i < 3 ? c * (8 - 2 * 125) / v : 0, 1e-16);
        for (int i = 0; i < s.frame.nlocal(); ++i) {
            EXPECT_EQ(s.frame.span(kAtom_fx)[i], 0);
            EXPECT_EQ(s.frame.span(kAtom_fy)[i], 0);
            EXPECT_EQ(s.frame.span(kAtom_fz)[i], 0);
        }
    }
}
