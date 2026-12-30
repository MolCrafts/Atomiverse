#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cpu/scf/dftd3.h"
#include "pins/wb97m_d3bj.h"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <utility>

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
cpu::Frame frame_for(const wb97m_d3bj_pins::Case& c)
{
    cpu::Frame f(static_cast<int>(c.z.size()));
    for (std::size_t i = 0; i < c.z.size(); ++i)
    {
        f.span(kAtom_atomic_number)[i] = c.z[i];
        f.span(kAtom_x)[i] = c.position[i][0] * units::kBohrInAngstrom;
        f.span(kAtom_y)[i] = c.position[i][1] * units::kBohrInAngstrom;
        f.span(kAtom_z)[i] = c.position[i][2] * units::kBohrInAngstrom;
    }
    return f;
}
} // namespace

TEST(D3BJ, RunMatchesReferenceEnergiesAndForces)
{
    D3BJ d3{1, .3908, .5660, 3.1280};
    ASSERT_EQ(wb97m_d3bj_pins::cases().size(), 404u);
    for (const auto& c : wb97m_d3bj_pins::cases())
    {
        SCOPED_TRACE(c.name);
        const auto f = frame_for(c);
        const auto& r = d3.calc_energy(f);
        ASSERT_EQ(r.forces.size(), c.z.size());
        EXPECT_NEAR(r.energy, c.energy, 1e-8);
        for (std::size_t i = 0; i < c.z.size(); ++i)
        {
            for (int d = 0; d < 3; ++d)
                EXPECT_NEAR(-r.forces[i][d], c.gradient[i][d], 1e-7) << i << ',' << d;
        }
    }
}

TEST(D3BJ, CompleteReferenceTablesAndConventions)
{
    const auto& p = cpu::gpw::d3_molecular_reference();
    for (int a = 1; a <= cpu::gpw::kD3MolecularMaxElem; ++a)
    {
        EXPECT_GT(p.rcov[a], 0);
        EXPECT_GT(p.r2r4[a], 0);
        ASSERT_GE(p.reference_count[a], 1);
        ASSERT_LE(p.reference_count[a], 7);
        for (int b = 1; b <= cpu::gpw::kD3MolecularMaxElem; ++b)
        {
            bool any_positive = false;
            for (int i = 0; i < p.reference_count[a]; ++i)
            {
                for (int j = 0; j < p.reference_count[b]; ++j)
                {
                    const double c6 = p.c6[a][b][7 * i + j];
                    EXPECT_GE(c6, 0);
                    EXPECT_DOUBLE_EQ(c6, p.c6[b][a][7 * j + i]);
                    any_positive = any_positive || c6 > 0;
                }
            }
            EXPECT_TRUE(any_positive) << a << ' ' << b;
        }
    }
    // Covalent radii in Bohr with the factor k2 = 4/3.
    EXPECT_DOUBLE_EQ(p.rcov[1], (4.0 / 3.0) * .32 * units::kAngstromInBohr);
}

TEST(D3BJ, SmallCoordinationTailsAndNormalizedDerivatives)
{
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
    for (int i = 0; i < 2; ++i)
    {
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

TEST(D3BJ, FrameOverwriteAndConstPurity)
{
    const auto& c = wb97m_d3bj_pins::cases()[0];
    auto f = frame_for(c);
    D3BJ d3{1, .3908, .5660, 3.1280};
    f.meta.set(kEnergy, 123.0);
    for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
        std::fill(f.span(k).data(), f.span(k).data() + f.nlocal(), 17);
    d3.calc_energy(static_cast<const cpu::Frame&>(f));
    EXPECT_EQ(f.meta.get(kEnergy), 123);
    d3.calc_energy(f);
    EXPECT_NEAR(f.meta.get(kEnergy), c.energy * units::kHartreeInEv, 1e-12);
    for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < f.nlocal(); ++i)
            EXPECT_EQ(f.span(k)[i], 17);
    }
    for (int trial = 0; trial < 2; ++trial)
    {
        d3.calc_forces(f);
        for (std::size_t i = 0; i < c.z.size(); ++i)
        {
            for (int d = 0; d < 3; ++d)
            {
                auto k = d == 0 ? kAtom_fx : (d == 1 ? kAtom_fy : kAtom_fz);
                EXPECT_NEAR(f.span(k)[i], -c.gradient[i][d] * units::kHartreeInEv / units::kBohrInAngstrom, 1e-9);
            }
        }
    }
}

TEST(D3BJ, LaunchAccumulatesOnceAndHonorsForceRequest)
{
    const auto& c = wb97m_d3bj_pins::cases()[0];
    auto f = frame_for(c);
    D3BJ d3{1, .3908, .5660, 3.1280};
    cpu::Context runtime;
    runtime.units = units::from_style("metal");
    d3.build({runtime, f});
    f.meta.set(kEnergy, 3.0);
    for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
        std::fill(f.span(k).data(), f.span(k).data() + f.nlocal(), 4);
    d3.launch({runtime, f, 0, 0, false, false});
    EXPECT_NEAR(f.meta.get(kEnergy), 3 + c.energy * units::kHartreeInEv, 1e-12);
    for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < f.nlocal(); ++i)
            EXPECT_EQ(f.span(k)[i], 4);
    }
    d3.launch({runtime, f, 0, 0, true, false});
    EXPECT_NEAR(f.meta.get(kEnergy), 3 + 2 * c.energy * units::kHartreeInEv, 1e-12);
    for (std::size_t i = 0; i < c.z.size(); ++i)
    {
        for (int d = 0; d < 3; ++d)
        {
            auto k = d == 0 ? kAtom_fx : (d == 1 ? kAtom_fy : kAtom_fz);
            EXPECT_NEAR(f.span(k)[i], 4 - c.gradient[i][d] * units::kHartreeInEv / units::kBohrInAngstrom, 1e-9);
        }
    }
    runtime.exec.forces_requested = false;
    const double fx = f.span(kAtom_fx)[0];
    d3.launch({runtime, f, 0, 0, true, false});
    EXPECT_EQ(f.span(kAtom_fx)[0], fx);
}

TEST(D3BJ, ValidationAndPopulationReuse)
{
    EXPECT_THROW((D3BJ{1, .3908, .566, 3.128, 0, 60}), std::invalid_argument);
    EXPECT_THROW((D3BJ{1, .3908, .566, std::numeric_limits<double>::quiet_NaN()}), std::invalid_argument);
    auto f = frame_for(wb97m_d3bj_pins::cases()[0]);
    D3BJ d3{1, .3908, .566, 3.128};
    f.span(kAtom_atomic_number)[0] = 0;
    EXPECT_THROW(d3.calc_energy(f), std::invalid_argument);
    f.span(kAtom_atomic_number)[0] = 104;
    EXPECT_THROW(d3.calc_energy(f), std::invalid_argument);
    f.span(kAtom_atomic_number)[0] = 53; // elemental I survives regardless of ECP.
    EXPECT_NO_THROW(d3.calc_energy(f));
    cpu::Frame empty(0);
    EXPECT_EQ(d3.calc_forces(empty).energy, 0);
    EXPECT_EQ(empty.meta.get(kEnergy), 0);
    EXPECT_NO_THROW(d3.calc_energy(f));
}

TEST(D3BJ, LaunchUsesElectronUnitsForCoordinatesEnergyAndForces)
{
    const auto& c = wb97m_d3bj_pins::cases()[0];
    auto f = frame_for(c);
    for (auto k : {kAtom_x, kAtom_y, kAtom_z})
    {
        for (int i = 0; i < f.nlocal(); ++i)
            f.span(k)[i] *= units::kAngstromInBohr;
    }
    for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
        std::fill_n(f.span(k).data(), f.nlocal(), 0.);
    f.meta.set(kEnergy, 0.);
    cpu::Context runtime;
    runtime.units = units::from_style("electron");
    D3BJ d3{1, .3908, .5660, 3.1280};
    d3.build({runtime, f});
    d3.launch({runtime, f, 0, 0, true, false});
    EXPECT_NEAR(f.meta.get(kEnergy), c.energy, 1e-12);
    for (int i = 0; i < f.nlocal(); ++i)
    {
        int d = 0;
        for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            EXPECT_NEAR(f.span(k)[i], -c.gradient[i][d], 1e-9);
            ++d;
        }
    }
}

TEST(D3BJ, ForcesIncludeCoordinationNeighborsBeyondPairCutoff)
{
    cpu::Frame f(3);
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_atomic_number)[i] = 6;
        f.span(kAtom_x)[i] = (i == 2 ? -4. : 3. * i) * units::kBohrInAngstrom;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
    }
    // Only atoms 0 and 1 disperse. Atom 2 changes the C6 of that pair.
    D3BJ extended{1, .7875, .4289, 4.4407, 5, 3.5};
    D3BJ truncated{1, .7875, .4289, 4.4407, 3.5, 3.5};
    const double force = extended.calc_forces(f).forces[2][0];
    EXPECT_GT(std::abs(force), 1e-9);
    EXPECT_EQ(truncated.calc_forces(f).forces[2][0], 0);
    constexpr double h = 1e-5;
    f.span(kAtom_x)[2] -= h * units::kBohrInAngstrom;
    const double left = extended.calc_energy(f).energy;
    f.span(kAtom_x)[2] += 2 * h * units::kBohrInAngstrom;
    const double right = extended.calc_energy(f).energy;
    EXPECT_NEAR(force, (left - right) / (2 * h), 1e-12);
}

TEST(D3BJ, CalcEnergyIncludesAtmForcesWithoutMutatingFrame)
{
    // simple-dftd3 1.7.0, dftd3_get_dispersion, isolated PBE-D3(BJ),
    // s9=1, alpha=14, cutoffs 60/40/40 Bohr. E and -gradient in atomic units.
    constexpr double xyz[3][3] = {{0, 0, 0}, {3.52, .24, -.15}, {1.23, 5.04, .81}};
    constexpr double force[3][3] = {{-1.2212350327000325e-4, 7.379032842111268e-5, 1.9493252023191112e-5},
                                    {1.0708081440067877e-4, 8.396360319455325e-5, 8.776923935622751e-6},
                                    {1.5042688869324501e-5, -1.5775393161566594e-4, -2.8270175958813863e-5}};
    cpu::Frame frame(3);
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 6 + i;
        frame.span(kAtom_x)[i] = xyz[i][0] * units::kBohrInAngstrom;
        frame.span(kAtom_y)[i] = xyz[i][1] * units::kBohrInAngstrom;
        frame.span(kAtom_z)[i] = xyz[i][2] * units::kBohrInAngstrom;
    }
    frame.meta.set(kEnergy, 17.);
    D3BJ d3{1, .7875, .4289, 4.4407, 40, 60, 1};
    const auto& result = d3.calc_energy(std::as_const(frame));
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 17.);
    EXPECT_NEAR(result.energy, -.0012039461638060297, 1e-10);
    for (int i = 0; i < 3; ++i)
    {
        for (int d = 0; d < 3; ++d)
            EXPECT_NEAR(result.forces[i][d], force[i][d], 1e-9);
    }
}
