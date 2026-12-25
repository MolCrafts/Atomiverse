#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cpu/scf/dftd3.h"
#include "pins/wb97m_d3bj.h"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace {
using namespace ATV;
using namespace ATV::cpu::scf;
cpu::Frame frame_for(const wb97m_d3bj_pins::Case& c) {
    cpu::Frame f(c.z.size());
    for (std::size_t i = 0; i < c.z.size(); ++i) {
        f.span(kAtom_atomic_number)[i] = c.z[i];
        f.span(kAtom_x)[i] = c.pos[i][0] * units::kBohrInAngstrom;
        f.span(kAtom_y)[i] = c.pos[i][1] * units::kBohrInAngstrom;
        f.span(kAtom_z)[i] = c.pos[i][2] * units::kBohrInAngstrom;
    }
    return f;
}
void compare(int group) {
    D3BJ d3{1, .3908, .5660, 3.1280};
    int count = 0;
    double ep = 0, eo = 0, gp = 0, go = 0;
    for (const auto& c : wb97m_d3bj_pins::cases) {
        const bool pair = c.name.starts_with("pair_");
        const bool molecule = c.name.starts_with("water_")
                              || c.name.starts_with("bromomethane_")
                              || c.name.starts_with("iodomethane_");
        if ((group == 0 && !molecule) || (group == 1 && !pair)
            || (group == 2 && (pair || molecule)))
            continue;
        ++count;
        auto f = frame_for(c);
        const auto& r = d3.run(static_cast<const cpu::Frame&>(f));
        ASSERT_EQ(r.forces.size(), c.z.size());
        ep = std::max(ep, std::abs(r.energy - c.ep));
        eo = std::max(eo, std::abs(r.energy - c.eo));
        EXPECT_NEAR(r.energy, c.ep, 1e-8) << c.name << " PySCF";
        EXPECT_NEAR(r.energy, c.eo, 1e-8) << c.name << " original";
        for (std::size_t i = 0; i < c.z.size(); ++i)
            for (int d = 0; d < 3; ++d) {
                gp = std::max(gp, std::abs(-r.forces[i][d] - c.gp[i][d]));
                go = std::max(go, std::abs(-r.forces[i][d] - c.go[i][d]));
                EXPECT_NEAR(-r.forces[i][d], c.gp[i][d], 1e-7)
                    << c.name << ' ' << i << ',' << d << " PySCF";
                EXPECT_NEAR(-r.forces[i][d], c.go[i][d], 1e-7)
                    << c.name << ' ' << i << ',' << d << " original";
            }
    }
    EXPECT_EQ(count, group == 0 ? 9 : (group == 1 ? 360 : 35));
    testing::Test::RecordProperty("pyscf_max_energy_Ha", ep);
    testing::Test::RecordProperty("original_max_energy_Ha", eo);
    testing::Test::RecordProperty("pyscf_max_gradient_Ha_Bohr", gp);
    testing::Test::RecordProperty("original_max_gradient_Ha_Bohr", go);
}
} // namespace
TEST(D3BJ, DualOracleConformers) { compare(0); }
TEST(D3BJ, DualOracleAllSpicePairs) { compare(1); }
TEST(D3BJ, DualOracleEnvironmentsAndCutoffs) { compare(2); }

TEST(D3BJ, CompleteReferenceTablesAndConventions) {
    const auto& p = cpu::gpw::d3_molecular_reference();
    for (int a = 1; a <= cpu::gpw::kD3MolecularMaxElem; ++a) {
        EXPECT_GT(p.rcov[a], 0);
        EXPECT_GT(p.r2r4[a], 0);
        ASSERT_GE(p.reference_count[a], 1);
        ASSERT_LE(p.reference_count[a], 7);
        for (int b = 1; b <= cpu::gpw::kD3MolecularMaxElem; ++b) {
            bool any_positive = false;
            for (int i = 0; i < p.reference_count[a]; ++i)
                for (int j = 0; j < p.reference_count[b]; ++j) {
                    const double c6 = p.c6[a][b][7 * i + j];
                    EXPECT_GE(c6, 0);
                    EXPECT_DOUBLE_EQ(c6, p.c6[b][a][7 * j + i]);
                    any_positive = any_positive || c6 > 0;
                }
            EXPECT_TRUE(any_positive) << a << ' ' << b;
        }
    }
    // The molecular model keeps simple-dftd3's k2-folded mctc radii, distinct
    // from the CP2K radii of the periodic dispersion::D3Params consumers.
    EXPECT_NE(p.rcov[1], (4.0 / 3.0) * .32 / 0.52917720859);
}

TEST(D3BJ, SmallCoordinationTailsAndNormalizedDerivatives) {
    cpu::gpw::D3MolecularWorkspace w;
    w.resize(2);
    w.z = {1, 1};
    w.pos = {{{0, 0, 0}}, {{12, 0, 0}}};
    const auto& p = cpu::gpw::d3_molecular_reference();
    D3BJResult result;
    result.forces.resize(2);
    w.evaluate(p, 1, .3908, .5660, 3.128, 40, 60, result.energy, result.forces);
    const double count = 1 / (1 + std::exp(-16 * (2 * p.rcov[1] / 12 - 1)));
    EXPECT_LT(count, 1e-6);
    EXPECT_GT(count, 0);
    EXPECT_DOUBLE_EQ(w.cn[0], count);
    for (int i = 0; i < 2; ++i) {
        EXPECT_NEAR(w.weight[i][0] + w.weight[i][1], 1, 1e-15);
        EXPECT_NEAR(w.derivative[i][0] + w.derivative[i][1], 0, 1e-15);
    }
    const auto* storage = w.weight.data();
    const auto* force_storage = result.forces.data();
    w.pos[1][0] = 50;
    w.evaluate(p, 1, .3908, .5660, 3.128, 40, 60, result.energy, result.forces);
    EXPECT_EQ(w.weight.data(), storage);
    EXPECT_EQ(result.forces.data(), force_storage);
    EXPECT_EQ(w.cn[0], 0);
    EXPECT_LT(result.energy, 0); // pair cutoff is independent of CN cutoff
    w.pos[1][0] = 61;
    w.evaluate(p, 1, .3908, .5660, 3.128, 40, 60, result.energy, result.forces);
    EXPECT_EQ(result.energy, 0);
    for (const auto& f : result.forces)
        EXPECT_EQ(f, (std::array<double, 3>{}));
}

TEST(D3BJ, FrameOverwriteAndConstPurity) {
    const auto& c = wb97m_d3bj_pins::cases[0];
    auto f = frame_for(c);
    D3BJ d3{1, .3908, .5660, 3.1280};
    f.meta.set(kEnergy, 123.0);
    for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
        std::fill(f.span(k).data(), f.span(k).data() + f.nlocal(), 17);
    d3.run(static_cast<const cpu::Frame&>(f));
    EXPECT_EQ(f.meta.get(kEnergy), 123);
    d3.run(f);
    EXPECT_NEAR(f.meta.get(kEnergy), c.ep * units::kHartreeInEv, 1e-12);
    for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
        for (std::size_t i = 0; i < f.nlocal(); ++i)
            EXPECT_EQ(f.span(k)[i], 17);
    for (int trial = 0; trial < 2; ++trial) {
        d3.forces(f);
        for (std::size_t i = 0; i < c.z.size(); ++i)
            for (int d = 0; d < 3; ++d) {
                auto k = d == 0 ? kAtom_fx : (d == 1 ? kAtom_fy : kAtom_fz);
                EXPECT_NEAR(f.span(k)[i],
                            -c.gp[i][d] * units::kHartreeInEv
                                / units::kBohrInAngstrom,
                            1e-9);
            }
    }
}

TEST(D3BJ, LaunchAccumulatesOnceAndHonorsForceRequest) {
    const auto& c = wb97m_d3bj_pins::cases[0];
    auto f = frame_for(c);
    D3BJ d3{1, .3908, .5660, 3.1280};
    cpu::Context runtime;
    runtime.units = units::from_style("metal");
    d3.build({runtime, f});
    f.meta.set(kEnergy, 3.0);
    for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
        std::fill(f.span(k).data(), f.span(k).data() + f.nlocal(), 4);
    d3.launch({runtime, f, 0, 0, false, false});
    EXPECT_NEAR(f.meta.get(kEnergy), 3 + c.ep * units::kHartreeInEv, 1e-12);
    for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
        for (std::size_t i = 0; i < f.nlocal(); ++i)
            EXPECT_EQ(f.span(k)[i], 4);
    d3.launch({runtime, f, 0, 0, true, false});
    EXPECT_NEAR(f.meta.get(kEnergy), 3 + 2 * c.ep * units::kHartreeInEv, 1e-12);
    for (std::size_t i = 0; i < c.z.size(); ++i)
        for (int d = 0; d < 3; ++d) {
            auto k = d == 0 ? kAtom_fx : (d == 1 ? kAtom_fy : kAtom_fz);
            EXPECT_NEAR(
                f.span(k)[i],
                4 - c.gp[i][d] * units::kHartreeInEv / units::kBohrInAngstrom,
                1e-9);
        }
    runtime.exec.forces_requested = false;
    const double fx = f.span(kAtom_fx)[0];
    d3.launch({runtime, f, 0, 0, true, false});
    EXPECT_EQ(f.span(kAtom_fx)[0], fx);
}

TEST(D3BJ, ValidationAndPopulationReuse) {
    EXPECT_THROW((D3BJ{1, .3908, .566, 3.128, 0, 60}), std::invalid_argument);
    EXPECT_THROW(
        (D3BJ{1, .3908, .566, std::numeric_limits<double>::quiet_NaN()}),
        std::invalid_argument);
    auto f = frame_for(wb97m_d3bj_pins::cases[0]);
    D3BJ d3{1, .3908, .566, 3.128};
    f.span(kAtom_atomic_number)[0] = 0;
    EXPECT_THROW(d3.run(f), std::invalid_argument);
    f.span(kAtom_atomic_number)[0] = 104;
    EXPECT_THROW(d3.run(f), std::invalid_argument);
    f.span(kAtom_atomic_number)[0] =
        53; // elemental I survives regardless of ECP.
    EXPECT_NO_THROW(d3.run(f));
    cpu::Frame empty(0);
    EXPECT_EQ(d3.forces(empty).energy, 0);
    EXPECT_EQ(empty.meta.get(kEnergy), 0);
    EXPECT_NO_THROW(d3.run(f));
}

TEST(D3BJ, LaunchUsesElectronUnitsForCoordinatesEnergyAndForces) {
    const auto& c = wb97m_d3bj_pins::cases[0];
    auto f = frame_for(c);
    for (auto k : {kAtom_x, kAtom_y, kAtom_z})
        for (std::size_t i = 0; i < f.nlocal(); ++i)
            f.span(k)[i] *= units::kAngstromInBohr;
    for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
        std::fill_n(f.span(k).data(), f.nlocal(), 0.);
    f.meta.set(kEnergy, 0.);
    cpu::Context runtime;
    runtime.units = units::from_style("electron");
    D3BJ d3{1, .3908, .5660, 3.1280};
    d3.build({runtime, f});
    d3.launch({runtime, f, 0, 0, true, false});
    EXPECT_NEAR(f.meta.get(kEnergy), c.ep, 1e-12);
    for (std::size_t i = 0; i < f.nlocal(); ++i) {
        int d = 0;
        for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz}) {
            EXPECT_NEAR(f.span(k)[i], -c.gp[i][d], 1e-9);
            ++d;
        }
    }
}

TEST(D3BJ, ForcesIncludeCoordinationNeighborsBeyondPairCutoff) {
    cpu::Frame f(3);
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_atomic_number)[i] = 6;
        f.span(kAtom_x)[i] = (i == 2 ? -4. : 3. * i) * units::kBohrInAngstrom;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
    }
    // Only atoms 0 and 1 disperse. Atom 2 changes the C6 of that pair.
    D3BJ extended{1, .7875, .4289, 4.4407, 5, 3.5};
    D3BJ truncated{1, .7875, .4289, 4.4407, 3.5, 3.5};
    const double force = extended.forces(f).forces[2][0];
    EXPECT_GT(std::abs(force), 1e-9);
    EXPECT_EQ(truncated.forces(f).forces[2][0], 0);
    constexpr double h = 1e-5;
    f.span(kAtom_x)[2] -= h * units::kBohrInAngstrom;
    const double left = extended.run(f).energy;
    f.span(kAtom_x)[2] += 2 * h * units::kBohrInAngstrom;
    const double right = extended.run(f).energy;
    EXPECT_NEAR(force, (left - right) / (2 * h), 1e-12);
}
