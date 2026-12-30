#include "atomiverse/cpu/scf/mbd.h"

#include <array>
#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"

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

TEST(MBD, CalcEnergyScreensDistortedWater)
{
    // libMBD 0.16.0, rsscs, beta=0.83, a=6, nfreq=15. First OHH of
    // b8e7e3a61c molecular-ts dimer, PySCF 2.15.1 RHF/STO-3G level 3
    // and HORTON 2.3.5 proatoms. Translate the oxygen to the origin [Bohr].
    constexpr double xyz[][3] = {{0, 0, 0}, {1.72, .28, .43}, {-.68, 1.66, -.46}};
    constexpr double ratios[] = {.28265308500306546, .38946966823297374, .3441629368290025};
    constexpr double alpha[] = {1.594630167998858, 1.7642694051678784, 1.560991047314949};
    Frame frame(3);
    frame.block("atoms").insert(kAtomHirshfeldRatio.key, kHirshfeldRatioColumn);
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = xyz[i][0] * units::kBohrInAngstrom;
        frame.span(kAtom_y)[i] = xyz[i][1] * units::kBohrInAngstrom;
        frame.span(kAtom_z)[i] = xyz[i][2] * units::kBohrInAngstrom;
        frame.span(kAtomHirshfeldRatio)[i] = ratios[i];
    }
    MBD model;
    EXPECT_NEAR(model.calc_energy(frame), -0.00020826906952864377, 1e-8);
    ASSERT_EQ(model.screened_alpha().size(), 3u);
    for (int i = 0; i < 3; ++i)
        EXPECT_NEAR(model.screened_alpha()[i], alpha[i], 1e-6 * alpha[i]);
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
} // namespace
