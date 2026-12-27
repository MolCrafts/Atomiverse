#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/dftd4.h"
#include "atomiverse/cpu/scf/internal/fixed_charge_dispersion.h"
#include <cmath>
#include <gtest/gtest.h>

namespace {
using namespace ATV;
using cpu::scf::D4;

TEST(Dftd4, FixedChargeDispersionUsesPairedReferencesAndNeutralTriples) {
    using namespace cpu::scf::internal;
    const std::vector<int> z{6, 7, 8};
    const std::vector<std::array<double, 3>> xyz{
        {0, 0, 0}, {2.6, 0, 0}, {-1, 2, 0}};
    const std::vector<double> q{0.3, -0.1, -0.2};
    std::vector<double> eeq, shift, full;
    const auto original =
        cpu::scf::dftd4_fixed_charges(z, xyz, q, 1, 2.7, 0.52, 5, 0, eeq);
    const auto pair = fixed_charge_dispersion(D4Reference::GFN2, z, xyz, q, 1,
                                              2.7, 0.52, 5, 0, shift);
    const auto atm = fixed_charge_dispersion(D4Reference::GFN2, z, xyz, q, 1,
                                             2.7, 0.52, 5, 5, full);
    EXPECT_NE(original.energy, pair.energy);
    EXPECT_NE(eeq, shift);
    EXPECT_NE(pair.energy, atm.energy);
    EXPECT_EQ(shift, full);
}

TEST(Dftd4, FixedChargeDispersionRejectsMissingGfn2References) {
    using namespace cpu::scf::internal;
    std::vector<double> shift;
    EXPECT_THROW(fixed_charge_dispersion(D4Reference::GFN2, {9, 1},
                                         {{0, 0, 0}, {2, 0, 0}}, {0, 0}, 1, 2.7,
                                         0.52, 5, 0, shift),
                 std::runtime_error);
}

TEST(D4, EnergyVanishesWithoutAnInteractingPair) {
    const D4 method{.s9 = 1};
    EXPECT_EQ(method.energy(cpu::Frame(0)), 0);
    cpu::Frame atom(1);
    atom.span(kAtom_atomic_number)[0] = 8;
    EXPECT_EQ(method.energy(atom), 0);
    cpu::Frame pair(2);
    pair.span(kAtom_atomic_number)[0] = pair.span(kAtom_atomic_number)[1] = 6;
    pair.span(kAtom_x)[1] = 61 * units::kBohrInAngstrom;
    pair.box = cpu::Box::cubic(32);
    EXPECT_EQ(method.energy(pair), 0);
    pair.span(kAtom_x)[1] = 59 * units::kBohrInAngstrom;
    EXPECT_LT(method.energy(pair), 0);
}

TEST(D4, EnergyRejectsUnsupportedSpecies) {
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 95;
    EXPECT_THROW(D4{}.energy(f), std::runtime_error);
}

TEST(D4, ForcesVanishWithoutAnInteractingPair) {
    const D4 method{.s9 = 1};
    EXPECT_TRUE(method.forces(cpu::Frame(0)).empty());
    cpu::Frame atom(1);
    atom.span(kAtom_atomic_number)[0] = 8;
    const auto forces = method.forces(atom);
    ASSERT_EQ(forces.size(), 1u);
    for (double component : forces.front())
        EXPECT_EQ(component, 0.0);
}

TEST(D4, ForcesRejectUnsupportedSpecies) {
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 0;
    EXPECT_THROW(D4{}.forces(f), std::runtime_error);
}

TEST(D4, ForcesDifferentiateChargeResponseAndNeutralTriples) {
    cpu::Frame f(3);
    auto z = f.span(kAtom_atomic_number);
    z[0] = 35;
    z[1] = 17;
    z[2] = 35;
    auto x = f.span(kAtom_x);
    x[1] = 3.6;
    x[2] = 1.3;
    f.span(kAtom_y)[2] = 3.5;
    f.span(kAtom_z)[2] = 0.7;
    double pair[2], atm[2];
    for (int q : {0, 1}) {
        D4 method{.charge = double(q)};
        for (int s9 : {0, 1}) {
            method.s9 = s9;
            const auto forces = method.forces(f);
            ASSERT_EQ(forces.size(), 3u);
            constexpr double h = 1e-4;
            const double initial = x[1];
            x[1] = initial + h * units::kBohrInAngstrom;
            const double plus = method.energy(f);
            x[1] = initial - h * units::kBohrInAngstrom;
            const double minus = method.energy(f);
            x[1] = initial;
            EXPECT_NEAR(forces[1][0], (minus - plus) / (2 * h), 1e-10);
            if (s9)
                atm[q] = forces[1][0] - pair[q];
            else
                pair[q] = forces[1][0];
        }
    }
    EXPECT_GT(std::abs(pair[0] - pair[1]), 1e-7);
    EXPECT_GT(std::abs(atm[0]), 1e-8);
    EXPECT_NEAR(atm[0], atm[1], 1e-15);
}

TEST(D4, ForcesFollowTranslatedAndPermutedAtoms) {
    cpu::Frame a(3), b(3);
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        a.span(kAtom_atomic_number)[i] = b.span(kAtom_atomic_number)[j] = i + 6;
        a.span(kAtom_x)[i] = i;
        a.span(kAtom_y)[i] = i * i;
        b.span(kAtom_x)[j] = i + 4;
        b.span(kAtom_y)[j] = i * i - 2;
    }
    const D4 method{.s9 = 1};
    const auto fa = method.forces(a), fb = method.forces(b);
    ASSERT_EQ(fa.size(), 3u);
    ASSERT_EQ(fb.size(), 3u);
    for (int d = 0; d < 3; ++d) {
        EXPECT_NEAR(fa[0][d] + fa[1][d] + fa[2][d], 0, 1e-14);
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(fa[i][d], fb[(i + 1) % 3][d], 1e-14);
    }
}
} // namespace
