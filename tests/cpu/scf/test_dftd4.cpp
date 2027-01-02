#include "atomiverse/core/unit_constants.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/dftd4.h"
#include "atomiverse/cpu/scf/internal/fixed_charge_dispersion.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV;
using cpu::scf::D4;

TEST(Dftd4, FixedChargeDispersionUsesPairedReferencesAndNeutralTriples)
{
    using namespace cpu::scf::internal;
    const std::vector<int> z{6, 7, 8};
    const std::vector<std::array<double, 3>> xyz{{0, 0, 0}, {2.6, 0, 0}, {-1, 2, 0}};
    const std::vector<double> q{0.3, -0.1, -0.2};
    std::vector<double> eeq;
    std::vector<double> shift;
    std::vector<double> full;
    const auto original = fixed_charge_dispersion(D4Reference::EEQ, z, xyz, q, 1, 2.7, 0.52, 5, 0, eeq);
    const auto pair = fixed_charge_dispersion(D4Reference::GFN2, z, xyz, q, 1, 2.7, 0.52, 5, 0, shift);
    const auto atm = fixed_charge_dispersion(D4Reference::GFN2, z, xyz, q, 1, 2.7, 0.52, 5, 5, full);
    EXPECT_NE(original.energy, pair.energy);
    EXPECT_NE(eeq, shift);
    EXPECT_NE(pair.energy, atm.energy);
    EXPECT_EQ(shift, full);

    const std::vector<std::vector<int>> lower{{}, {0}, {0, 1}};
    std::vector<double> potential;
    const auto trial =
        fixed_charge_dispersion(D4Reference::GFN2, z, xyz, q, 1, 2.7, 0.52, 5, 5, potential, true, lower);
    EXPECT_TRUE(trial.forces.empty());
    EXPECT_EQ(potential, full);
    EXPECT_THROW(fixed_charge_dispersion(D4Reference::GFN2, z, xyz, q, 1, 2.7, 0.52, 5, 5, potential, true),
                 std::invalid_argument);
}

TEST(Dftd4, FixedChargeDispersionSaturatesAtZeroEffectiveCharge)
{
    using namespace cpu::scf::internal;
    // H has Zeff = 1. At q = -1 e, the D4 scale reaches exp(3) with zero slope.
    std::vector<double> shift;
    const auto pair = [&](double q) {
        return fixed_charge_dispersion(D4Reference::GFN2, {1, 1}, {{0, 0, 0}, {2, 0, 0}}, {q, q}, 1, 2.7, 0.52, 5, 0,
                                       shift);
    };
    const auto saturated = pair(-1.);
    EXPECT_LT(saturated.energy, 0.);
    ASSERT_EQ(shift.size(), 2u);
    EXPECT_EQ(shift[0], 0.);
    EXPECT_EQ(shift[1], 0.);
    EXPECT_EQ(pair(-1.1).energy, saturated.energy);
    EXPECT_EQ(pair(std::nextafter(-1., 0.)).energy, saturated.energy);
}

TEST(Dftd4, FixedChargeDispersionSwitchesGfn2PairsAndChargeShifts)
{
    using namespace cpu::scf::internal;
    std::vector<double> shift;
    auto pair = [&](double r, double q, D4Reference model = D4Reference::GFN2) {
        return fixed_charge_dispersion(model, {6, 8}, {{0, 0, 0}, {r, 0, 0}}, {q, -0.2}, 1, 2.7, 0.52, 5, 0, shift);
    };
    constexpr double h = 1e-5;
    constexpr double q = 0.2;
    for (double r : {49.95, 49.975, 50.0})
    {
        const auto result = pair(r, q);
        const double dq = shift[0];
        const double left = pair(r - h, q).energy;
        const double right = pair(r + h, q).energy;
        EXPECT_NEAR(result.forces[1][0], (left - right) / (2 * h), 1e-13);
        const double minus = pair(r, q - h).energy;
        const double plus = pair(r, q + h).energy;
        EXPECT_NEAR(dq, (plus - minus) / (2 * h), 1e-17);
    }
    EXPECT_LT(pair(49.95, q).energy, 0);
    EXPECT_EQ(pair(50, q).energy, 0);
    EXPECT_EQ(shift[0], 0);
    EXPECT_LT(pair(50, q, D4Reference::EEQ).energy, 0);
}

TEST(Dftd4, FixedChargeDispersionSwitchesNeutralAtmEdges)
{
    using namespace cpu::scf::internal;
    std::vector<double> shift;
    // Turn off pair terms to isolate the triple. Two edges switch together.
    auto triple = [&](double r, double q, D4Reference model = D4Reference::GFN2) {
        return fixed_charge_dispersion(model, {6, 7, 8}, {{0, 0, 0}, {r, 0, 0}, {0.8 * r, 0.6 * r, 0}}, {q, -q, 0}, 0,
                                       0, 0.52, 5, 5, shift);
    };
    constexpr double h = 5e-7;
    for (double r : {24.95, 24.975, 25.0})
    {
        const auto result = triple(r, 0.2);
        EXPECT_EQ(result.energy, triple(r, 0).energy);
        EXPECT_EQ(shift[0], 0);
        const double left = triple(r - h, 0).energy;
        const double right = triple(r + h, 0).energy;
        EXPECT_NEAR(result.forces[1][0] + 0.8 * result.forces[2][0] + 0.6 * result.forces[2][1],
                    (left - right) / (2 * h), 1e-16);
    }
    EXPECT_NE(triple(24.95, 0).energy, 0);
    EXPECT_EQ(triple(25, 0).energy, 0);
    EXPECT_NE(triple(25, 0, D4Reference::EEQ).energy, 0);
}

TEST(Dftd4, FixedChargeDispersionRespondsToFluorineCharge)
{
    using namespace cpu::scf::internal;
    std::vector<double> shift;
    auto energy = [&](double q) {
        return fixed_charge_dispersion(D4Reference::GFN2, {9, 1}, {{0, 0, 0}, {2, 0, 0}}, {q, 0.3}, 1, 2.7, 0.52, 5, 0,
                                       shift)
            .energy;
    };
    constexpr double q = -0.3;
    constexpr double h = 1e-5;
    EXPECT_LT(energy(q), 0);
    ASSERT_EQ(shift.size(), 2u);
    const double dq = shift[0];
    EXPECT_NE(dq, 0);
    const double minus = energy(q - h);
    EXPECT_NEAR(dq, (energy(q + h) - minus) / (2 * h), 1e-12);
}

TEST(Dftd4, FixedChargeDispersionMatchesBoronAndChlorineMolecules)
{
    using namespace cpu::scf::internal;
    // xtb 6.8.0 (103e542) mol.xyz --gfn 2 --grad --json --etemp 0 --acc 0.0001
    // --norestart --chrg 0 --uhf 0 --parallel 1. XYZ in Angstrom, xtbout.json
    // partial charges in e, and the "-> dispersion" line in Eh.
    auto check = [](const std::vector<int>& z, std::vector<std::array<double, 3>> xyz, const std::vector<double>& q,
                    double reference) {
        for (auto& position : xyz)
        {
            for (double& coordinate : position)
                coordinate *= units::kAngstromInBohr;
        }
        std::vector<double> shift;
        const auto result = fixed_charge_dispersion(D4Reference::GFN2, z, xyz, q, 1, 2.7, 0.52, 5, 5, shift);
        // Charges are printed to eight decimals and the dispersion energy to twelve.
        EXPECT_NEAR(result.energy, reference, 1e-10);
    };
    check({5, 1, 1, 1}, {{0, 0, 0}, {1.20, 0.04, -0.03}, {-0.62, 1.01, 0.07}, {-0.55, -1.06, -0.02}},
          {0.24497462, -0.08349949, -0.08003784, -0.08143729}, -0.000591492558);
    check({6, 17, 1, 1, 1},
          {{0, 0, 0}, {0.07, -0.08, 1.81}, {1.03, 0.04, -0.36}, {-0.54, 0.90, -0.33}, {-0.48, -0.87, -0.42}},
          {-0.02532164, -0.19844865, 0.07453899, 0.07349837, 0.07573293}, -0.001299768013);
    check({5, 17, 9, 9}, {{0.03, -0.02, 0.06}, {1.76, 0.17, -0.11}, {-0.74, 1.09, 0.19}, {-0.58, -1.23, -0.09}},
          {0.59888032, -0.14238208, -0.22783550, -0.22866274}, -0.001526245645);
}

TEST(Dftd4, FixedChargeDispersionRespondsToBothAtomicCharges)
{
    using namespace cpu::scf::internal;
    std::vector<double> shift;
    // Positive charge contracts the reference polarizabilities. Each
    // positive shift weakens the attractive two-body dispersion energy.
    for (const std::vector<int>& numbers :
         {std::vector{3, 11}, std::vector{5, 17}, std::vector{15, 16}, std::vector{35, 53}})
    {
        SCOPED_TRACE(testing::PrintToString(numbers));
        auto pair = [&](double first, double second) {
            return fixed_charge_dispersion(D4Reference::GFN2, numbers, {{0, 0, 0}, {4, 0, 0}}, {first, second}, 1, 2.7,
                                           0.52, 5, 0, shift)
                .energy;
        };
        const double neutral = pair(0, 0);
        ASSERT_EQ(shift.size(), 2u);
        EXPECT_GT(shift[0], 0.);
        EXPECT_GT(shift[1], 0.);
        EXPECT_LT(neutral, 0.);
        EXPECT_GT(pair(0.1, 0), neutral);
        EXPECT_GT(pair(0, 0.1), neutral);
    }
}

TEST(Dftd4, FixedChargeDispersionRejectsMissingGfn2References)
{
    using namespace cpu::scf::internal;
    std::vector<double> shift;
    for (int z : {10, 14, 34, 52})
    {
        try
        {
            fixed_charge_dispersion(D4Reference::GFN2, {z, 1}, {{0, 0, 0}, {2, 0, 0}}, {0, 0}, 1, 2.7, 0.52, 5, 0,
                                    shift);
            FAIL() << "expected missing references for Z=" << z;
        }
        catch (const std::runtime_error& e)
        {
            EXPECT_NE(std::string(e.what()).find("GFN2 D4 requires H/Li/B/C/N/O/F/Na/P/S/Cl/Br/I"), std::string::npos);
        }
    }
}

TEST(D4, SettersStoreValuesAndRejectInvalidOnes)
{
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    D4 method;
    method.set_damping(1.0, 0.9, 0.4, 5.0);
    EXPECT_EQ(method.s8(), 0.9);
    EXPECT_EQ(method.a2(), 5.0);
    EXPECT_THROW(method.set_damping(1.0, nan, 0.4, 5.0), std::invalid_argument);
    EXPECT_THROW(method.set_three_body(nan), std::invalid_argument);
    EXPECT_THROW(method.set_charge(nan), std::invalid_argument);
    EXPECT_THROW(method.set_reference_weighting(3, 2, 0), std::invalid_argument);
    EXPECT_EQ(method.s8(), 0.9);
    EXPECT_EQ(method.wf(), 6.0);
}

TEST(D4, EnergyVanishesWithoutAnInteractingPair)
{
    D4 method;
    method.set_three_body(1);
    EXPECT_EQ(method.calc_energy(cpu::Frame(0)), 0);
    cpu::Frame atom(1);
    atom.span(kAtom_atomic_number)[0] = 8;
    EXPECT_EQ(method.calc_energy(atom), 0);
    cpu::Frame pair(2);
    pair.span(kAtom_atomic_number)[0] = pair.span(kAtom_atomic_number)[1] = 6;
    pair.span(kAtom_x)[1] = 61 * units::kBohrInAngstrom;
    pair.box = cpu::Box::cubic(32);
    EXPECT_EQ(method.calc_energy(pair), 0);
    pair.span(kAtom_x)[1] = 59 * units::kBohrInAngstrom;
    EXPECT_LT(method.calc_energy(pair), 0);
}

TEST(D4, EnergyRejectsUnsupportedSpecies)
{
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 95;
    EXPECT_THROW((void)D4{}.calc_energy(f), std::runtime_error);
}

TEST(D4, ForcesVanishWithoutAnInteractingPair)
{
    D4 method;
    method.set_three_body(1);
    EXPECT_TRUE(method.calc_forces(cpu::Frame(0)).empty());
    cpu::Frame atom(1);
    atom.span(kAtom_atomic_number)[0] = 8;
    const auto forces = method.calc_forces(atom);
    ASSERT_EQ(forces.size(), 1u);
    for (double component : forces.front())
        EXPECT_EQ(component, 0.0);
}

TEST(D4, ForcesRejectUnsupportedSpecies)
{
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 0;
    EXPECT_THROW(static_cast<void>(D4{}.calc_forces(f)), std::runtime_error);
}

TEST(D4, ForcesDifferentiateChargeResponseAndNeutralTriples)
{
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
    double pair[2] = {};
    double atm[2] = {};
    for (int q : {0, 1})
    {
        D4 method;
        method.set_charge(q);
        for (int s9 : {0, 1})
        {
            method.set_three_body(s9);
            const auto forces = method.calc_forces(f);
            ASSERT_EQ(forces.size(), 3u);
            constexpr double h = 1e-4;
            const double initial = x[1];
            x[1] = initial + h * units::kBohrInAngstrom;
            const double plus = method.calc_energy(f);
            x[1] = initial - h * units::kBohrInAngstrom;
            const double minus = method.calc_energy(f);
            x[1] = initial;
            EXPECT_NEAR(forces[1][0], (minus - plus) / (2 * h), 1e-10);
            if (s9)
            {
                atm[q] = forces[1][0] - pair[q];
            }
            else
            {
                pair[q] = forces[1][0];
            }
        }
    }
    EXPECT_GT(std::abs(pair[0] - pair[1]), 1e-7);
    EXPECT_GT(std::abs(atm[0]), 1e-8);
    EXPECT_NEAR(atm[0], atm[1], 1e-15);
}

TEST(D4, ForcesFollowTranslatedAndPermutedAtoms)
{
    cpu::Frame a(3);
    cpu::Frame b(3);
    for (int i = 0; i < 3; ++i)
    {
        int j = (i + 1) % 3;
        a.span(kAtom_atomic_number)[i] = b.span(kAtom_atomic_number)[j] = i + 6;
        a.span(kAtom_x)[i] = i;
        a.span(kAtom_y)[i] = i * i;
        b.span(kAtom_x)[j] = i + 4;
        b.span(kAtom_y)[j] = i * i - 2;
    }
    D4 method;
    method.set_three_body(1);
    const auto fa = method.calc_forces(a);
    const auto fb = method.calc_forces(b);
    ASSERT_EQ(fa.size(), 3u);
    ASSERT_EQ(fb.size(), 3u);
    for (int d = 0; d < 3; ++d)
    {
        EXPECT_NEAR(fa[0][d] + fa[1][d] + fa[2][d], 0, 1e-14);
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(fa[i][d], fb[(i + 1) % 3][d], 1e-14);
    }
}
} // namespace
