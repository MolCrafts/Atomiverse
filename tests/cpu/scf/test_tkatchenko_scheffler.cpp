#include "atomiverse/cpu/scf/rks.h"
#include "atomiverse/cpu/scf/tkatchenko_scheffler.h"
#include <gtest/gtest.h>
using namespace ATV::cpu::scf;
TEST(TkatchenkoScheffler, ConstructorRejectsInvalidDamping)
{
    RHF hf(BasisSet::STO3G);
    EXPECT_THROW(TkatchenkoScheffler(hf, 0, 20), std::invalid_argument);
    EXPECT_THROW(TkatchenkoScheffler(hf, 1, NAN), std::invalid_argument);
}
TEST(TkatchenkoScheffler, RunRejectsPeriodicAndUnknownAtoms)
{
    RHF hf(BasisSet::STO3G);
    TkatchenkoScheffler ts(hf, .94, 20);
    ATV::cpu::Frame f(1);
    f.span(ATV::kAtom_atomic_number)[0] = 7;
    EXPECT_THROW(ts.calc_forces(f), std::invalid_argument);
    f.span(ATV::kAtom_atomic_number)[0] = 6;
    f.box = ATV::cpu::Box::cubic(10);
    EXPECT_THROW(ts.calc_forces(f), std::invalid_argument);
}

TEST(TkatchenkoScheffler, ConstructorRejectsInvalidRksDamping)
{
    RKS ks(BasisSet::STO3G, ATV::cpu::xc::XCType::PBE);
    EXPECT_THROW(TkatchenkoScheffler(ks, -1, 20), std::invalid_argument);
    EXPECT_THROW(TkatchenkoScheffler(ks, 0.94, INFINITY), std::invalid_argument);
}

TEST(TkatchenkoScheffler, CalcVolumesRejectsRksReference)
{
    RKS ks(BasisSet::STO3G, ATV::cpu::xc::XCType::PBE);
    TkatchenkoScheffler ts(ks, 0.94, 20);
    ATV::cpu::Frame frame(1);
    frame.span(ATV::kAtom_atomic_number)[0] = 8;
    EXPECT_THROW(ts.calc_volumes(frame), std::invalid_argument);
    EXPECT_FALSE(ks.has_result());
}

TEST(TkatchenkoScheffler, CalcForcesRejectsRksHybridOverride)
{
    RKS ks(BasisSet::STO3G, ATV::cpu::xc::XCType::PBE);
    TkatchenkoScheffler ts(ks, 0.94, 20);
    ATV::cpu::Frame frame(1);
    ks.set_exact_exchange(0.25);
    frame.span(ATV::kAtom_atomic_number)[0] = 8;
    frame.meta.get(ATV::kEnergy) = 11;
    frame.span(ATV::kAtom_fx)[0] = 7;
    EXPECT_THROW(ts.calc_forces(frame), std::invalid_argument);
    EXPECT_FALSE(ks.has_result());
    EXPECT_EQ(frame.meta.get(ATV::kEnergy), 11);
    EXPECT_EQ(frame.span(ATV::kAtom_fx)[0], 7);
    EXPECT_THROW((void)ts.correction(), std::logic_error);
}

TEST(TkatchenkoScheffler, CalcEnergyRejectsUnsupportedReference)
{
    ATV::cpu::Frame frame(1);
    frame.span(ATV::kAtom_atomic_number)[0] = 8;
    RKS ks(BasisSet::STO3G, ATV::cpu::xc::XCType::PBE);
    TkatchenkoScheffler ts(ks, 0.94, 20);
    ks.set_grid(GridLevel::SG1);
    EXPECT_THROW(ts.calc_energy(frame), std::invalid_argument);
    ks.set_grid(GridLevel::Fine);
    ks.set_ghost_atoms({0});
    EXPECT_THROW(ts.calc_energy(frame), std::invalid_argument);
    ks.set_ghost_atoms({});
    ks.set_external_field({1e-5, 0, 0});
    EXPECT_THROW(ts.calc_energy(frame), std::invalid_argument);
    EXPECT_FALSE(ks.has_result());
}

TEST(TkatchenkoScheffler, CalcEnergyRejectsInvalidGeometry)
{
    RKS ks(BasisSet::STO3G, ATV::cpu::xc::XCType::PBE);
    TkatchenkoScheffler ts(ks, 0.94, 20);
    ATV::cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(ATV::kAtom_atomic_number)[i] = 1;
        for (auto key : {ATV::kAtom_x, ATV::kAtom_y, ATV::kAtom_z})
            frame.span(key)[i] = 0;
    }
    EXPECT_THROW(ts.calc_energy(frame), std::invalid_argument);
    frame.span(ATV::kAtom_x)[0] = NAN;
    EXPECT_THROW(ts.calc_energy(frame), std::invalid_argument);
    EXPECT_FALSE(ks.has_result());
}

TEST(TkatchenkoScheffler, CalcEnergyRejectsOddElectronCount)
{
    RKS ks(BasisSet::STO3G, ATV::cpu::xc::XCType::PBE);
    TkatchenkoScheffler ts(ks, 0.94, 20);
    ATV::cpu::Frame frame(1);
    frame.span(ATV::kAtom_atomic_number)[0] = 1;
    EXPECT_THROW(ts.calc_energy(frame), std::invalid_argument);
    EXPECT_FALSE(ks.has_result());
}
