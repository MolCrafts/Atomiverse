#include "atomiverse/core/unit_constants.h"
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

TEST(TkatchenkoScheffler, CalcVolumesFromBareDensity)
{
    // molecular_ts.npy, b8e7e3a61c dimer, methanol and shifted dimer.
    // PySCF 2.15.1 RHF/STO-3G signed level 3, HORTON 2.3.5 neutral proatoms.
    struct Site
    {
        int number;
        double x, y, z, volume;
    };
    const auto check = [](const std::array<Site, 6>& sites) {
        ATV::cpu::Frame frame(6);
        for (int i = 0; i < 6; ++i)
        {
            frame.span(ATV::kAtom_atomic_number)[i] = sites[i].number;
            frame.span(ATV::kAtom_x)[i] = sites[i].x * ATV::units::kBohrInAngstrom;
            frame.span(ATV::kAtom_y)[i] = sites[i].y * ATV::units::kBohrInAngstrom;
            frame.span(ATV::kAtom_z)[i] = sites[i].z * ATV::units::kBohrInAngstrom;
        }
        RHF hf(BasisSet::STO3G, 0, 1e-13, 200);
        hf.set_convergence(1e-13, 1e-12);
        const auto volumes = TkatchenkoScheffler(hf, .94, 20).calc_volumes(frame);
        ASSERT_EQ(volumes.size(), sites.size());
        for (int i = 0; i < 6; ++i)
            EXPECT_NEAR(volumes[i], sites[i].volume, 1e-7);
    };
    check({{{8, 0.1, 0.3, -0.4, 0.28265308500306546},
            {1, 1.82, 0.58, 0.03, 0.38946966823297374},
            {1, -0.58, 1.96, -0.86, 0.3441629368290025},
            {8, 5.55, 0.7, 0.61, 0.2922539507483422},
            {1, 6.83, 1.4, -0.43, 0.3461855238434414},
            {1, 5.62, -1.09, 0.21, 0.35742896727404533}}});
    check({{{6, 0.02, 0.18, 0.1, 0.47397450347728043},
            {8, 2.61, 0.53, 0.48, 0.3440433974540565},
            {1, -0.84, 1.89, -0.25, 0.5167139473408783},
            {1, -0.38, -1.16, -1.51, 0.5137384854165117},
            {1, -0.93, -0.36, 1.84, 0.5174034419288053},
            {1, 3.38, -1.1, 0.72, 0.395681234221463}}});
    check({{{8, 0.1, 0.3, -0.4, 0.28316536101392237},
            {1, 1.82, 0.58, 0.03, 0.3949886989428597},
            {1, -0.58, 1.96, -0.86, 0.3448835523398346},
            {8, 5.32, 0.56, 0.68, 0.2974535319931788},
            {1, 6.83, 1.4, -0.43, 0.35516275453621676},
            {1, 5.62, -1.09, 0.21, 0.3615806317811927}}});
}
