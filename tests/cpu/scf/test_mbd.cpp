#include "atomiverse/cpu/scf/mbd.h"

#include <array>
#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/gpw/internal/mbd_dispersion.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/ts_grid.h"
#include "atomiverse/cpu/scf/internal/ts_host.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/units/frame.h"
#include "support/mbd_trimer.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu;
using ATV::cpu::scf::MBD;

TEST(MBD, ConstructorRejectsInvalidDamping)
{
    EXPECT_THROW(MBD(0, 6), std::invalid_argument);
    EXPECT_THROW(MBD(0.83, NAN), std::invalid_argument);
}

// First OHH of the molecular TS dimer, oxygen translated to the origin [Bohr].
constexpr double kWater[][3] = {{0, 0, 0}, {1.72, .28, .43}, {-.68, 1.66, -.46}};
// Hirshfeld ratios for both waters in the dimer, in OHH order.
constexpr double kRatios[] = {.28265308500306546, .38946966823297374, .3441629368290025,
                              .2922539507483422,  .3461855238434414,  .35742896727404533};

TEST(MBD, CalcEnergyScreensDistortedWater)
{
    // libMBD 0.16.0, rsscs, beta=0.83, a=6, nfreq=15. First OHH of
    // b8e7e3a61c molecular-ts dimer, PySCF 2.15.1 RHF/STO-3G level 3
    // and HORTON 2.3.5 proatoms. Translate the oxygen to the origin [Bohr].
    constexpr double alpha[] = {1.594630167998858, 1.7642694051678784, 1.560991047314949};
    Frame frame(3);
    frame.block("atoms").insert(kAtomHirshfeldRatio.key, kHirshfeldRatioColumn);
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = kWater[i][0] * units::kBohrInAngstrom;
        frame.span(kAtom_y)[i] = kWater[i][1] * units::kBohrInAngstrom;
        frame.span(kAtom_z)[i] = kWater[i][2] * units::kBohrInAngstrom;
        frame.span(kAtomHirshfeldRatio)[i] = kRatios[i];
    }
    MBD model;
    EXPECT_NEAR(model.calc_energy(frame), -0.00020826906952864377, 1e-8);
    ASSERT_EQ(model.screened_alpha().size(), 3u);
    for (int i = 0; i < 3; ++i)
        EXPECT_NEAR(model.screened_alpha()[i], alpha[i], 1e-6 * alpha[i]);
}

TEST(MBD, CalcEnergyScreensFrozenWaterDimer)
{
    // b8e7e3a61c molecular-ts dimer [Bohr]. PySCF 2.15.1 RHF/STO-3G
    // (1e-13 Ha, signed level 3), HORTON 2.3.5 neutral proatoms.
    // libMBD 0.16.0 cmbd_mbd_scs_energy rsscs: beta=.83, a=6, nfreq=15.
    constexpr double xyz[][3] = {{.1, .3, -.4},   {1.82, .58, .03},  {-.58, 1.96, -.86},
                                 {5.55, .7, .61}, {6.83, 1.4, -.43}, {5.62, -1.09, .21}};
    constexpr double alpha[] = {1.6052734272640448, 1.7608877149733286, 1.5627295364513547,
                                1.662895014892966,  1.5584542641422943, 1.6137592087957404};
    Frame frame(6);
    frame.block("atoms").insert(kAtomHirshfeldRatio.key, kHirshfeldRatioColumn);
    for (int i = 0; i < 6; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i % 3 == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = xyz[i][0] * units::kBohrInAngstrom;
        frame.span(kAtom_y)[i] = xyz[i][1] * units::kBohrInAngstrom;
        frame.span(kAtom_z)[i] = xyz[i][2] * units::kBohrInAngstrom;
        frame.span(kAtomHirshfeldRatio)[i] = kRatios[i];
    }
    MBD model(.83);
    EXPECT_NEAR(model.calc_energy(frame), -0.0007683719707394232, 1e-8);
    ASSERT_EQ(model.screened_alpha().size(), 6u);
    for (int i = 0; i < 6; ++i)
        EXPECT_NEAR(model.screened_alpha()[i], alpha[i], 1e-6 * alpha[i]);
}

TEST(MBD, CalcEnergyScreensFrozenTrimers)
{
    // libMBD 0.16.0 rsscs, beta=.83, a=6, nfreq=15. Repeat the distorted
    // OHH above at offsets (L,0,0) and (.23,.92,.19)*L in Bohr.
    const auto check = [](double length, double interaction, const std::array<double, 9>& alpha) {
        Frame frame(9);
        frame.block("atoms").insert(kAtomHirshfeldRatio.key, kHirshfeldRatioColumn);
        constexpr double offsets[][3] = {{0, 0, 0}, {1, 0, 0}, {.23, .92, .19}};
        for (int i = 0; i < 9; ++i)
        {
            const int a = i % 3;
            frame.span(kAtom_atomic_number)[i] = a == 0 ? 8 : 1;
            frame.span(kAtomHirshfeldRatio)[i] = kRatios[a];
            frame.span(kAtom_x)[i] = (kWater[a][0] + length * offsets[i / 3][0]) * units::kBohrInAngstrom;
            frame.span(kAtom_y)[i] = (kWater[a][1] + length * offsets[i / 3][1]) * units::kBohrInAngstrom;
            frame.span(kAtom_z)[i] = (kWater[a][2] + length * offsets[i / 3][2]) * units::kBohrInAngstrom;
        }
        MBD model;
        EXPECT_NEAR(model.calc_energy(frame) - 3 * (-0.00020826906952864377), interaction, 1e-8);
        ASSERT_EQ(model.screened_alpha().size(), 9u);
        for (int i = 0; i < 9; ++i)
            EXPECT_NEAR(model.screened_alpha()[i], alpha[i], 1e-6 * alpha[i]);
    };
    check(7., -0.0002832198243809536,
          {1.5956462921080268, 1.7639566873033257, 1.5609817737297969, 1.5944974328188184, 1.76461979637625,
           1.561676532415545, 1.594508646121967, 1.7642173178715306, 1.5610031391462333});
    check(10., -2.8797463877072715e-05,
          {1.594632918673584, 1.7642687093930778, 1.5609911495017812, 1.594629705393098, 1.7642702820803582,
           1.5609933052054774, 1.5946299215860094, 1.7642691522240996, 1.5609910886612834});
    constexpr double o = 1.594630167998858;
    constexpr double h1 = 1.7642694051678784;
    constexpr double h2 = 1.560991047314949;
    check(400., -4.884981308350689e-15, {o, h1, h2, o, h1, h2, o, h1, h2});
}

TEST(MBD, CalcEnergyRequiresSupportedAtomicNumbers)
{
    MBD model;
    Frame frame(1);
    frame.block("atoms").insert(kAtomHirshfeldRatio.key, kHirshfeldRatioColumn);
    frame.span(kAtom_x)[0] = 0;
    frame.span(kAtom_y)[0] = 0;
    frame.span(kAtom_z)[0] = 0;
    frame.span(kAtomHirshfeldRatio)[0] = 1;
    frame.span(kAtom_atomic_number)[0] = 103;
    EXPECT_THROW(model.calc_energy(frame), std::runtime_error);
    frame.block("atoms").erase(kAtom_atomic_number.key);
    EXPECT_THROW(model.calc_energy(frame), std::invalid_argument);
}

TEST(MBD, CalcEnergyRejectsEmptyOrGhostAtoms)
{
    MBD model;
    EXPECT_THROW(model.calc_energy(Frame{}), std::invalid_argument);
    Frame frame(2);
    frame.set_nlocal(1);
    frame.set_nghost(1);
    EXPECT_THROW(model.calc_energy(frame), std::invalid_argument);
}

TEST(MBD, CalcForcesRequiresNeutralRHF)
{
    Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    cpu::scf::RHF charged(cpu::scf::BasisSet::STO3G, -1);
    EXPECT_THROW(MBD{}.calc_forces(frame), std::invalid_argument);
    EXPECT_THROW(MBD{charged}.calc_forces(frame), std::invalid_argument);
    EXPECT_FALSE(charged.has_result());
}

TEST(MBD, ApplyTsCorrectionPublishesRelaxedTrimerForces)
{
    constexpr double force_unit = units::kHartreeInEv * units::kAngstromInBohr;
    for (const auto& pin : atv_test::Reference::load<std::array<atv_test::MbdTrimer, 2>>("molecular_mbd_forces"))
    {
        Frame frame(9);
        pin.populate(frame);
        const cpu::scf::internal::IntegralWorkspace ints(frame, cpu::scf::BasisSet::STO3G);
        const auto det = pin.determinant();
        const auto density = det.density_total();
        const cpu::scf::internal::TsGrid grid(ints, density);
        const auto z = frame.span(kAtom_atomic_number);
        cpu::gpw::internal::MbdDerivatives partials;
        const double energy = cpu::gpw::internal::mbd_rsscs_energy({z.data(), z.data() + frame.nlocal()},
                                                                   {pin.xyz.begin(), pin.xyz.end()}, nullptr, false,
                                                                   .83, 6, grid.volumes(), nullptr, nullptr, &partials);
        cpu::scf::RealMatrix gradient = xt::empty<double>({9, 3});
        cpu::scf::RealMatrix bare = xt::empty<double>({9, 3});
        for (int i = 0; i < 9; ++i)
        {
            EXPECT_NEAR(partials.adjoint[i], pin.adjoint[i], 1e-8);
            for (int d = 0; d < 3; ++d)
            {
                gradient(i, d) = partials.gradient[i][d];
                bare(i, d) = pin.rhf_gradient[i][d];
            }
        }
        grid.add_rhf_response(det, partials.adjoint, gradient);
        const cpu::scf::GradientResult correction{cpu::scf::FromHartreeBohr{}, gradient, energy};
        cpu::scf::GradientResult result{cpu::scf::FromHartreeBohr{}, bare, pin.rhf};
        Frame work(frame);
        cpu::scf::internal::apply_ts_correction(work, result, correction);
        units::publish_electronic_results(work, frame);
        EXPECT_NEAR(correction.energy / units::kHartreeInEv, pin.energy, 1e-8);
        EXPECT_NEAR(result.energy / units::kHartreeInEv, pin.rhf + pin.energy, 1e-8);
        EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), result.energy);
        EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyElectronic), result.energy);
        int d = 0;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            double net = 0;
            for (int i = 0; i < 9; ++i)
            {
                EXPECT_EQ(frame.span(key)[i], static_cast<StorageReal>(result.forces(i, d)));
                net += result.forces(i, d) / force_unit;
                for (int h = 0; h < 2; ++h)
                {
                    EXPECT_NEAR(-partials.gradient[i][d], pin.fixed_fd[h][i][d], 2e-6);
                    EXPECT_NEAR(correction.forces(i, d) / force_unit, pin.relaxed[h][i][d], 2e-6);
                    EXPECT_NEAR(result.forces(i, d) / force_unit, pin.total[h][i][d], 2e-6);
                }
            }
            EXPECT_NEAR(net, 0, 2e-6);
            ++d;
        }
    }
}
} // namespace
